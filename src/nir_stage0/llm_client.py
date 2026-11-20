"""OpenAI-compatible smoke checks shared by tests and the live runner."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

import httpx
from openai import OpenAI

from .config import LLMConfig

TOOL_NAME = "submit_smoke_result"
TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": "Return a short result proving that tool calling works.",
        "parameters": {
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"],
            "additionalProperties": False,
        },
    },
}


class ReasoningBudgetExhaustedError(ValueError):
    """Raised when a reasoning model emits no final answer before the limit."""


def _field_value(value: Any, name: str) -> Any:
    if isinstance(value, Mapping):
        return value.get(name)
    direct = getattr(value, name, None)
    if direct is not None:
        return direct
    model_extra = getattr(value, "model_extra", None)
    if isinstance(model_extra, Mapping):
        return model_extra.get(name)
    return None


def extract_reasoning_content(message: Any) -> str | None:
    """Normalize reasoning fields emitted by supported compatible providers."""

    for field in ("reasoning_content", "reasoning", "reasoning_details"):
        value = _field_value(message, field)
        if value is None or value == "" or value == [] or value == {}:
            continue
        if isinstance(value, str):
            return value
        try:
            return json.dumps(value, ensure_ascii=False, sort_keys=True)
        except TypeError:
            return str(value)
    return None


def extract_reasoning_tokens(usage: Any) -> int | None:
    """Read reasoning-token usage without double-counting completion tokens."""

    if usage is None:
        return None
    details = _field_value(usage, "completion_tokens_details")
    value = _field_value(details, "reasoning_tokens") if details is not None else None
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def build_chat_completion_kwargs(
    config: LLMConfig,
    *,
    messages: Sequence[Mapping[str, Any]],
    max_tokens: int,
    **extra: Any,
) -> dict[str, Any]:
    """Build one request using the provider's supported reasoning syntax."""

    payload: dict[str, Any] = {
        "model": config.llm_model,
        "messages": list(messages),
        "max_tokens": max_tokens,
        "temperature": config.temperature,
        **extra,
    }
    if config.reasoning_api == "flat":
        payload["reasoning_effort"] = config.reasoning_effort
    elif config.reasoning_api == "object":
        payload["extra_body"] = {"reasoning": {"effort": config.reasoning_effort}}
    return payload


def _raise_if_reasoning_exhausted(response: Any) -> None:
    del response
    raise ReasoningBudgetExhaustedError(
        "LLM exhausted its reasoning budget without returning final content"
    )


def create_openai_client(
    config: LLMConfig,
    *,
    timeout: float = 60.0,
    http_client: httpx.Client | None = None,
) -> OpenAI:
    return OpenAI(
        api_key=config.api_token,
        base_url=config.base_url,
        max_retries=0,
        timeout=timeout,
        http_client=http_client,
    )


def run_chat_smoke(client: OpenAI, config: LLMConfig) -> str:
    response = client.chat.completions.create(
        **build_chat_completion_kwargs(
            config,
            messages=[
                {
                    "role": "user",
                    "content": "Hello! Identify yourself in one short sentence.",
                }
            ],
            max_tokens=config.max_tokens,
        )
    )
    content = response.choices[0].message.content
    if not content or not content.strip():
        _raise_if_reasoning_exhausted(response)
        raise ValueError("LLM returned an empty chat completion")
    return content.strip()


def run_tool_smoke(client: OpenAI, config: LLMConfig) -> dict[str, str]:
    response = client.chat.completions.create(
        **build_chat_completion_kwargs(
            config,
            messages=[
                {
                    "role": "user",
                    "content": "Call submit_smoke_result exactly once with a short answer.",
                }
            ],
            max_tokens=config.max_tokens,
            tools=[TOOL_SCHEMA],
            tool_choice={"type": "function", "function": {"name": TOOL_NAME}},
        )
    )
    calls = response.choices[0].message.tool_calls or []
    if len(calls) != 1 or calls[0].function.name != TOOL_NAME:
        _raise_if_reasoning_exhausted(response)
        raise ValueError(f"expected exactly one {TOOL_NAME} tool call")
    arguments = json.loads(calls[0].function.arguments)
    if set(arguments) != {"answer"} or not isinstance(arguments["answer"], str):
        raise ValueError("tool arguments do not match the smoke-test schema")
    return arguments
