# AIDE

Minimal agentic framework for iterative code improvement using a tree-based search with **draft → debug → improve** operations.

## Quick Start

```bash
python3 -m venv venv && source venv/bin/activate
pip install openai
export OPENAI_API_KEY="sk-..."
```

### Using the OpenAI Backend

```python
from agent import AIDE, AgentConfig
from openai_backend import openai_chat, openai_chat_json

agent = AIDE(
    config=AgentConfig(steps=10),
    source_code="your code here",
    metric_name="accuracy",
    maximize=True,
    generate_chat=openai_chat,
    eval_chat_json=openai_chat_json,
)

for _ in range(agent.config.steps):
    node = agent.next_candidate()
    exec_output = execute(node.code)  # you implement this
    agent.update_latest_candidate(exec_output)
```

### Run the Example

```bash
python test_sorting.py
```

Optimizes bubble sort (~4950 comparisons) → mergesort variant (~500 comparisons). Takes ~30-60 seconds, uses ~10k input / ~3k output tokens.

## Custom LLM Backend

Implement two callables matching these signatures:

```python
def my_chat(system: str, user: str) -> tuple[str, dict[str, int]]:
    """Returns (response_text, {"input_tokens": N, "output_tokens": M})"""
    ...

def my_chat_json(system: str, user: str) -> tuple[dict, dict[str, int]]:
    """Returns (parsed_json, usage_dict)"""
    ...
```

## Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `steps` | 10 | Total optimization steps |
| `num_drafts` | 5 | Initial solutions before improving |
| `debug_prob` | 0.5 | Probability of debugging vs improving |
| `max_debug_depth` | 3 | Max consecutive debug attempts |
