from __future__ import annotations

import json
import math
import random
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional, Protocol, Tuple


# -----------------
# Utility functions
# -----------------


def wrap_code(code: str, lang: str = "") -> str:
    return f"```{lang}\n{code}\n```"


def extract_code(s: str) -> str:
    # Extract all ```...``` blocks (any language) and join them
    matches = re.findall(r"```(\S*)?\n*(.*?)\n*```", s, re.DOTALL)
    return "\n\n".join(m[1] for m in matches)


def extract_text_up_to_code(s: str) -> str:
    # Natural language section before the first code block
    if "```" not in s:
        return ""
    return s[: s.find("```")].strip()


def trim_long_string(s: str, threshold: int = 5100, k: int = 2500) -> str:
    if len(s) <= threshold:
        return s
    first_k = s[:k]
    last_k = s[-k:]
    truncated_len = len(s) - 2 * k
    return f"{first_k}\n ... [{truncated_len} characters truncated] ... \n{last_k}"


def extract_json_from_str(s: str) -> Dict[str, Any]:
    """
    Try to parse JSON either as a bare object or inside ```json ... ``` fences.
    """
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        m = re.search(r"```json\s*(.*?)\s*```", s, re.DOTALL)
        if not m:
            raise ValueError("Could not find JSON in string")
        return json.loads(m.group(1))


# ---------------
# Metric handling
# ---------------


@dataclass(order=False)
class MetricValue:
    value: Optional[float]
    maximize: bool

    def __gt__(self, other: "MetricValue") -> bool:  # type: ignore[override]
        if self.value is None:
            return False
        if other.value is None:
            return True
        if self.value == other.value:
            return False
        comp = self.value > other.value
        return comp if self.maximize else not comp

    def __eq__(self, other: object) -> bool:  # type: ignore[override]
        if not isinstance(other, MetricValue):
            return NotImplemented
        return self.value == other.value and self.maximize == other.maximize

    @property
    def is_worst(self) -> bool:
        return self.value is None

    @property
    def safe_value(self) -> float:
        return self.value if self.value is not None else math.nan


class WorstMetricValue(MetricValue):
    """Sentinel for worst possible metric value."""

    def __init__(self) -> None:
        super().__init__(value=None, maximize=True)


# ----------
# Node / Tree
# ----------


@dataclass(eq=False)
class Node:
    # metadata
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    step: Optional[int] = None
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    # tree links
    parent: Optional["Node"] = None
    children: set["Node"] = field(default_factory=set)

    # payload
    code: str = ""
    plan: Optional[str] = None

    # execution and eval
    term_out_raw: Optional[str] = None
    analysis: Optional[str] = None
    metric: Optional[MetricValue] = None
    is_buggy: bool = False

    # bookkeeping
    usage: Dict[str, int] = field(
        default_factory=lambda: {"input_tokens": 0, "output_tokens": 0}
    )

    def __post_init__(self) -> None:
        if self.parent is not None:
            self.parent.children.add(self)

    @property
    def stage_name(self) -> Literal["draft", "debug", "improve"]:
        if self.parent is None:
            return "draft"
        return "debug" if self.parent.is_buggy else "improve"

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0

    @property
    def term_out(self) -> Optional[str]:
        return trim_long_string(self.term_out_raw) if self.term_out_raw is not None else None

    def __hash__(self) -> int:
        return hash(self.id)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Node) and self.id == other.id

    @property
    def debug_depth(self) -> int:
        if self.stage_name != "debug":
            return 0
        assert self.parent is not None
        return self.parent.debug_depth + 1

    def update_usage(self, usage: Dict[str, int]) -> None:
        for k in ("input_tokens", "output_tokens"):
            self.usage[k] = self.usage.get(k, 0) + usage.get(k, 0)


@dataclass
class Tree:
    nodes: List[Node] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.nodes)

    def append(self, node: Node) -> None:
        node.step = len(self.nodes)
        self.nodes.append(node)

    @property
    def draft_nodes(self) -> List[Node]:
        return [n for n in self.nodes if n.parent is None]

    @property
    def buggy_nodes(self) -> List[Node]:
        return [n for n in self.nodes if n.is_buggy]

    @property
    def good_nodes(self) -> List[Node]:
        return [
            n
            for n in self.nodes
            if (not n.is_buggy) and n.metric is not None and n.metric.value is not None
        ]

    def get_best_node(self, only_good: bool = True) -> Optional[Node]:
        nodes = self.good_nodes if only_good else self.nodes
        if not nodes:
            return None
        return max(nodes, key=lambda n: n.metric)  # type: ignore[arg-type]

    def get_most_recent_node(self) -> Node:
        assert self.nodes, "Tree is empty"
        return max(self.nodes, key=lambda n: n.step or -1)

    def generate_summary(self, include_code: bool = False) -> str:
        parts: List[str] = []
        for n in self.good_nodes:
            p = f"Design: {n.plan}\n"
            if include_code:
                p += f"Code:\n{n.code}\n"
            p += f"Results: {n.analysis}\n"
            p += f"Metric: {n.metric.value if n.metric else None}\n"
            parts.append(p)
        return "\n-------------------------------\n".join(parts) if parts else "No successful solutions yet."


# --------------
# LLM interfaces
# --------------


class ChatFn(Protocol):
    def __call__(self, system: str, user: str, **kwargs: Any) -> Tuple[str, Dict[str, int]]:
        ...


class JsonChatFn(Protocol):
    def __call__(self, system: str, user: str, **kwargs: Any) -> Tuple[Dict[str, Any], Dict[str, int]]:
        ...


@dataclass
class SearchPolicyConfig:
    num_drafts: int = 5
    debug_prob: float = 0.5
    max_debug_depth: int = 3

    def __post_init__(self) -> None:
        assert self.num_drafts > 0
        assert 0.0 <= self.debug_prob <= 1.0
        assert self.max_debug_depth > 0


@dataclass
class AgentConfig:
    steps: int = 10
    search_policy: SearchPolicyConfig = field(default_factory=SearchPolicyConfig)


# -----
# Agent
# -----


class AIDE:
    """
    Minimal AIDE agent.

    You provide:
        - source_code: baseline code
        - metric_name and maximize flag
        - generate_chat: LLM for plan + code
        - eval_chat_json: LLM that returns a JSON dict review
    """

    def __init__(
        self,
        config: AgentConfig,
        source_code: str,
        metric_name: str,
        maximize: bool,
        generate_chat: ChatFn,
        eval_chat_json: JsonChatFn,
        additional_instructions: Optional[str] = None,
        solution_tree: Optional[Tree] = None,
    ) -> None:
        assert isinstance(maximize, bool)
        self.config = config
        self.source_code = source_code
        self.metric_name = metric_name
        self.maximize = maximize
        self.generate_chat = generate_chat
        self.eval_chat_json = eval_chat_json
        self.additional_instructions = additional_instructions
        self.solution_tree = solution_tree or Tree()
        assert len(self.solution_tree) <= self.config.steps

    @property
    def _prompt_resp_fmt(self) -> str:
        return (
            "Your response should be a brief (3-5 sentences) outline of your proposed solution in natural language, "
            "followed by a single markdown code block (wrapped in ```), which implements this solution. "
            "Do not use a language name in the code fence. "
            "Do not include tests or extra examples unless explicitly requested."
        )

    # -------- search policy ----------

    def search_policy(self) -> Optional[Node]:
        # 1) Draft until you have enough starting points
        if len(self.solution_tree.draft_nodes) < self.config.search_policy.num_drafts:
            return None

        # 2) Debug with some probability
        if random.random() < self.config.search_policy.debug_prob:
            debuggable = [
                n
                for n in self.solution_tree.buggy_nodes
                if n.is_leaf and n.debug_depth <= self.config.search_policy.max_debug_depth
            ]
            if debuggable:
                return random.choice(debuggable)

        # 3) Otherwise greedily improve the best good node
        good = self.solution_tree.good_nodes
        if not good:
            return None
        return self.solution_tree.get_best_node()

    # -------- generation helpers ----------

    def _plan_and_code(
        self,
        system_prompt: str,
        user_prompt: str,
        retries: int = 3,
    ) -> Tuple[str, Optional[str], Dict[str, int]]:
        total_usage = {"input_tokens": 0, "output_tokens": 0}
        last_code: Optional[str] = None
        last_plan: str = ""

        for _ in range(retries):
            out, usage = self.generate_chat(system_prompt, user_prompt)
            total_usage["input_tokens"] += usage.get("input_tokens", 0)
            total_usage["output_tokens"] += usage.get("output_tokens", 0)

            plan = extract_text_up_to_code(out)
            code = extract_code(out)

            last_plan, last_code = plan, code
            if plan and code:
                break

        return last_plan, last_code, total_usage

    # -------- operations: draft / debug / improve ----------

    def _draft(self) -> Node:
        history = self.solution_tree.generate_summary(include_code=False)
        prompt = {
            "Guidelines": (
                "You are an expert engineer and scientist. "
                "Design a solution that can replace the base code to optimize the target metric. "
                "Use the history section to avoid repeating previous ideas."
            ),
            "Base Code": self.source_code,
            "Goal": f"{'Maximize' if self.maximize else 'Minimize'} the {self.metric_name} metric.",
            "History": history,
            "Response Format": self._prompt_resp_fmt,
        }
        if self.additional_instructions:
            prompt["Additional Instructions"] = self.additional_instructions

        system_prompt = json.dumps(prompt, indent=2)
        user_prompt = "Propose an initial solution."

        plan, code, usage = self._plan_and_code(system_prompt, user_prompt)
        return Node(plan=plan, code=code or "", usage=usage)

    def _debug(self, parent: Node) -> Node:
        prompt = {
            "Guidelines": (
                "You wrote code that had a bug. "
                "Revise it to fix the bug. Return the full implementation, not a diff."
            ),
            "Base Code": self.source_code,
            "Goal": f"{'Maximize' if self.maximize else 'Minimize'} the {self.metric_name} metric.",
            "Previous Implementation": wrap_code(parent.code),
            "Execution Output": wrap_code(parent.term_out or ""),
            "Response Format": self._prompt_resp_fmt,
        }
        if self.additional_instructions:
            prompt["Additional Instructions"] = self.additional_instructions

        system_prompt = json.dumps(prompt, indent=2)
        user_prompt = "Fix the bug in the previous implementation."

        plan, code, usage = self._plan_and_code(system_prompt, user_prompt)
        return Node(plan=plan, code=code or "", parent=parent, usage=usage)

    def _improve(self, parent: Node) -> Node:
        history = self.solution_tree.generate_summary(include_code=False)
        prompt = {
            "Guidelines": (
                "You are given a working solution. "
                "Propose a single atomic change that is likely to improve the target metric. "
                "Return the full updated implementation and avoid repeating previous ideas from the history."
            ),
            "Base Code": self.source_code,
            "Goal": f"{'Maximize' if self.maximize else 'Minimize'} the {self.metric_name} metric.",
            "History": history,
            "Previous Solution": wrap_code(parent.code),
            "Response Format": self._prompt_resp_fmt,
        }
        if self.additional_instructions:
            prompt["Additional Instructions"] = self.additional_instructions

        system_prompt = json.dumps(prompt, indent=2)
        user_prompt = "Improve the previous solution with a single concrete change."

        plan, code, usage = self._plan_and_code(system_prompt, user_prompt)
        return Node(plan=plan, code=code or "", parent=parent, usage=usage)

    # -------- public loop API ----------

    def next_candidate(self) -> Node:
        """
        Decide what to do next and return a new candidate node.

        You then execute node.code yourself and call update_latest_candidate(...)
        with the terminal output.
        """
        parent = self.search_policy()
        if parent is None:
            node = self._draft()
        elif parent.is_buggy:
            node = self._debug(parent)
        else:
            node = self._improve(parent)

        self.solution_tree.append(node)
        return node

    def update_latest_candidate(self, exec_output: str) -> Dict[str, int]:
        """
        Feed back execution logs for the latest node.

        Returns eval LLM usage. The node in the tree is updated in place.
        """
        latest = self.solution_tree.get_most_recent_node()
        latest.term_out_raw = exec_output

        prompt = {
            "Guidelines": (
                "You executed the implementation below for the described task. "
                "Decide whether there is a bug, summarize the results, and extract the value of the optimization metric. "
                "If execution failed or the metric is missing, treat it as a bug."
            ),
            "Base Code": self.source_code,
            "Goal": f"{'Maximize' if self.maximize else 'Minimize'} the {self.metric_name} metric.",
            "Implementation": wrap_code(latest.code),
            "Execution Output": wrap_code(latest.term_out or ""),
            "Output format": (
                "Return a JSON object with keys: "
                "`is_bug` (boolean), `summary` (string), `metric` (number or null). "
                "Do not include any text before or after the JSON."
            ),
        }

        system_prompt = json.dumps(prompt, indent=2)
        user_prompt = "Evaluate the execution and return the JSON object."

        review, usage = self.eval_chat_json(system_prompt, user_prompt)
        latest.update_usage(usage)

        metric_val = review.get("metric")
        if not isinstance(metric_val, (int, float)):
            metric_val = None

        latest.analysis = review.get("summary", "")
        latest.is_buggy = bool(review.get("is_bug", True) or metric_val is None)

        if latest.is_buggy:
            latest.metric = WorstMetricValue()
        else:
            latest.metric = MetricValue(float(metric_val), maximize=self.maximize)

        return usage
