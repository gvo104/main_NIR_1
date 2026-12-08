"""OpenAI-compatible candidate generation with explicit transport semantics."""

from __future__ import annotations

import ast
import logging
import re
import time
from dataclasses import dataclass, field
import math
from typing import Any, Callable

import openai
from aide.utils.response import extract_code

from nir_stage0.config import LLMConfig
from nir_stage0.llm_client import (
    ReasoningBudgetExhaustedError,
    build_chat_completion_kwargs,
    extract_reasoning_content,
    extract_reasoning_tokens,
)

LOGGER = logging.getLogger(__name__)

TRANSIENT_ERRORS = (
    openai.APIConnectionError,
    openai.APITimeoutError,
    openai.RateLimitError,
    openai.InternalServerError,
)


class GenerationFormatError(ValueError):
    """The model returned a response that is not one candidate program."""


class TransportExhaustedError(RuntimeError):
    """All retries failed before a model response was received."""


class APIRequestError(RuntimeError):
    """A non-transient API error prevented candidate generation."""


@dataclass(frozen=True)
class RawGeneration:
    response: str | None
    request_seconds: float
    input_tokens: int | None
    output_tokens: int | None
    response_model: str | None
    finish_reason: str | None
    reasoning_content: str | None
    reasoning_tokens: int | None
    cost_rub: float | None = field(default=None, kw_only=True)


@dataclass(frozen=True)
class GenerationResult(RawGeneration):
    plan: str
    code: str


def parse_candidate_response(
    content: str | None, response: Any | None = None
) -> tuple[str, str]:
    if content is None or not content.strip():
        del response
        raise ReasoningBudgetExhaustedError(
            "LLM exhausted its reasoning budget without returning final content"
        )
    blocks = list(re.finditer(r"```(?:python)?\s*\n?.*?```", content, re.DOTALL))
    if len(blocks) != 1:
        raise GenerationFormatError(
            "response must contain exactly one fenced code block"
        )
    if content[: blocks[0].start()].strip():
        raise GenerationFormatError(
            "response must not contain text before the code block"
        )
    if content[blocks[0].end() :].strip():
        raise GenerationFormatError(
            "response must not contain text after the code block"
        )
    code = extract_code(content)
    if not code.strip():
        raise GenerationFormatError("response does not contain valid Python code")
    try:
        module = ast.parse(code, "<candidate>", "exec")
    except SyntaxError as exc:
        raise GenerationFormatError("candidate is not valid Python") from exc
    plan = ast.get_docstring(module) or ""
    if not plan.strip():
        raise GenerationFormatError("candidate must begin with a module docstring")
    return plan, code


def request_generation(
    client: Any,
    config: LLMConfig,
    prompt: str,
    *,
    attempts: int,
    sleep: Callable[[float], None] = time.sleep,
    response_format: dict[str, Any] | None = None,
    send_temperature: bool = True,
) -> RawGeneration:
    if attempts <= 0:
        raise ValueError("attempts must be positive")
    response = None
    started = time.monotonic()
    request = build_chat_completion_kwargs(
        config,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=config.aide_max_tokens,
    )
    if response_format is not None:
        request["response_format"] = response_format
    if not send_temperature:
        request.pop("temperature")
    for attempt in range(attempts):
        try:
            response = client.chat.completions.create(**request)
            break
        except TRANSIENT_ERRORS as exc:
            if isinstance(exc, openai.RateLimitError):
                LOGGER.warning("LLM HTTP 429 on attempt %d/%d", attempt + 1, attempts)
            if attempt + 1 == attempts:
                raise TransportExhaustedError(
                    f"LLM transport failed after {attempts} attempts: {type(exc).__name__}"
                ) from exc
            sleep((1.0, 5.0, 15.0)[min(attempt, 2)])
        except openai.APIError as exc:
            raise APIRequestError(
                f"LLM API request failed: {type(exc).__name__}"
            ) from exc
    assert response is not None
    choice = response.choices[0]
    content = choice.message.content
    usage = getattr(response, "usage", None)
    cost = getattr(usage, "cost", None) if config.provider == "routerai" else None
    if type(cost) not in (int, float) or not math.isfinite(cost) or cost < 0:
        cost = None
    return RawGeneration(
        response=content,
        request_seconds=time.monotonic() - started,
        input_tokens=getattr(usage, "prompt_tokens", None),
        output_tokens=getattr(usage, "completion_tokens", None),
        response_model=getattr(response, "model", None),
        finish_reason=getattr(choice, "finish_reason", None),
        reasoning_content=extract_reasoning_content(choice.message),
        reasoning_tokens=extract_reasoning_tokens(usage),
        cost_rub=cost,
    )


def parse_raw_generation(raw: RawGeneration) -> tuple[str, str]:
    if raw.response is None or not raw.response.strip():
        raise ReasoningBudgetExhaustedError(
            "LLM exhausted its reasoning budget without returning final content"
        )
    return parse_candidate_response(raw.response)


def generate_candidate(
    client: Any,
    config: LLMConfig,
    prompt: str,
    *,
    attempts: int,
    sleep: Callable[[float], None] = time.sleep,
) -> GenerationResult:
    raw = request_generation(
        client,
        config,
        prompt,
        attempts=attempts,
        sleep=sleep,
    )
    plan, code = parse_raw_generation(raw)
    return GenerationResult(**raw.__dict__, plan=plan, code=code)
