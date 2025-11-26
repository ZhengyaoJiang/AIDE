"""
OpenAI backend for AIDE agent.

Usage:
    from openai_backend import openai_chat, openai_chat_json
    
    agent = AIDE(
        ...
        generate_chat=openai_chat,
        eval_chat_json=openai_chat_json,
    )
"""

from __future__ import annotations

import os
from typing import Any, Dict, Tuple

from openai import OpenAI

from agent import extract_json_from_str

# Initialize client - uses OPENAI_API_KEY env var by default
_client: OpenAI | None = None


def get_client() -> OpenAI:
    """Get or create the OpenAI client."""
    global _client
    if _client is None:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY environment variable not set. "
                "Set it or call set_api_key() before using the OpenAI backend."
            )
        _client = OpenAI(api_key=api_key)
    return _client


def set_api_key(api_key: str) -> None:
    """Manually set the OpenAI API key."""
    global _client
    _client = OpenAI(api_key=api_key)


def openai_chat(
    system: str,
    user: str,
    model: str = "gpt-4.1-mini",
    **kwargs: Any,
) -> Tuple[str, Dict[str, int]]:
    """
    Standard chat completion returning text and usage stats.
    
    Args:
        system: System prompt
        user: User prompt
        model: OpenAI model name (default: gpt-4.1-mini)
        **kwargs: Additional arguments passed to chat.completions.create
        
    Returns:
        Tuple of (response_text, usage_dict)
    """
    client = get_client()
    
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    
    completion = client.chat.completions.create(
        model=model,
        messages=messages,
        **kwargs,
    )
    msg = completion.choices[0].message

    # Collapse OpenAI content parts to text
    if isinstance(msg.content, list):
        text = "".join(
            part.text for part in msg.content if getattr(part, "type", "") == "text"
        )
    else:
        text = str(msg.content) if msg.content else ""

    usage = {
        "input_tokens": completion.usage.prompt_tokens if completion.usage else 0,
        "output_tokens": completion.usage.completion_tokens if completion.usage else 0,
    }
    return text, usage


def openai_chat_json(
    system: str,
    user: str,
    model: str = "gpt-4.1-mini",
    **kwargs: Any,
) -> Tuple[Dict[str, Any], Dict[str, int]]:
    """
    Chat completion that parses response as JSON.
    
    Args:
        system: System prompt
        user: User prompt  
        model: OpenAI model name (default: gpt-4.1-mini)
        **kwargs: Additional arguments passed to chat.completions.create
        
    Returns:
        Tuple of (parsed_json_dict, usage_dict)
    """
    text, usage = openai_chat(system, user, model=model, **kwargs)
    review = extract_json_from_str(text)
    return review, usage

