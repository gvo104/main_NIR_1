from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import openai
import pytest

from nir_stage0.config import LLMConfig
from nir_stage0.llm_client import ReasoningBudgetExhaustedError
from nir_stage2.generator import (
    APIRequestError,
    GenerationFormatError,
    TransportExhaustedError,
    generate_candidate,
    parse_candidate_response,
    request_generation,
)


def _config() -> LLMConfig:
    return LLMConfig(
        api_token="secret",
        base_url="https://llm.example/v1",
        llm_model="qwen3.8-27b",
        max_tokens=4096,
        aide_max_tokens=32768,
        temperature=0.7,
        reasoning_effort="low",
        request_timeout=300,
        executor_image="fixture",
    )


def _response(content, *, reasoning=None, finish="stop"):
    message = SimpleNamespace(content=content, reasoning_content=reasoning)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason=finish)],
        usage=SimpleNamespace(
            prompt_tokens=10,
            completion_tokens=20,
            completion_tokens_details=SimpleNamespace(reasoning_tokens=7),
        ),
        model="served-qwen",
    )


def test_sends_expected_openai_compatible_request_and_parses_code():
    captured = {}

    class Completions:
        def create(self, **kwargs):
            captured.update(kwargs)
            return _response('```python\n"""Use persistence."""\nprint(\'ok\')\n```')

    client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
    result = generate_candidate(client, _config(), "prompt", attempts=3)

    assert captured["model"] == "qwen3.8-27b"
    assert captured["messages"] == [{"role": "user", "content": "prompt"}]
    assert captured["max_tokens"] == 32768
    assert captured["temperature"] == 0.7
    assert captured["reasoning_effort"] == "low"
    assert result.input_tokens == 10 and result.output_tokens == 20
    assert result.reasoning_tokens == 7
    assert result.plan == "Use persistence."
    assert "print" in result.code


def test_json_mode_is_serialized_by_openai_sdk_without_live_request():
    captured = {}

    def handle(request):
        captured.update(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "fixture",
                "object": "chat.completion",
                "created": 0,
                "model": "served-qwen",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": '{"directions": []}',
                        },
                    }
                ],
            },
        )

    with openai.OpenAI(
        api_key="fixture",
        base_url="https://fixture.invalid/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(handle)),
        max_retries=0,
    ) as client:
        result = request_generation(
            client,
            _config(),
            "Return a JSON object",
            attempts=1,
            response_format={"type": "json_object"},
        )
    assert captured["response_format"] == {"type": "json_object"}
    assert captured["model"] == "qwen3.8-27b"
    assert captured["max_tokens"] == 32768
    assert captured["reasoning_effort"] == "low"
    assert captured["messages"] == [{"role": "user", "content": "Return a JSON object"}]
    assert result.response == '{"directions": []}'


def test_rejects_response_without_plan_and_code():
    with pytest.raises(GenerationFormatError):
        parse_candidate_response("plain explanation")


@pytest.mark.parametrize(
    "content",
    [
        '```python\n"""one"""\nprint(1)\n```\n```python\nprint(2)\n```',
        '```python\n"""one"""\nprint(1)\n```\nextra text',
        'Plan.\n```python\n"""one"""\nprint(1)\n```',
        "```python\nprint(1)\n```",
        '```python\n"""broken"""\nif\n```',
    ],
)
def test_requires_exactly_one_final_code_block(content):
    with pytest.raises(GenerationFormatError):
        parse_candidate_response(content)


@pytest.mark.parametrize("reasoning", [None, "unfinished"])
def test_content_null_is_budget_exhaustion(reasoning):
    class Completions:
        def create(self, **kwargs):
            return _response(None, reasoning=reasoning)

    client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
    with pytest.raises(ReasoningBudgetExhaustedError):
        generate_candidate(client, _config(), "prompt", attempts=1)


def test_retries_only_transport_errors(monkeypatch):
    import nir_stage2.generator as generator

    class TemporaryTransportError(Exception):
        pass

    calls = 0

    class Completions:
        def create(self, **kwargs):
            nonlocal calls
            calls += 1
            raise TemporaryTransportError()

    monkeypatch.setattr(generator, "TRANSIENT_ERRORS", (TemporaryTransportError,))
    client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
    delays = []
    with pytest.raises(TransportExhaustedError, match="3 attempts"):
        generate_candidate(client, _config(), "prompt", attempts=3, sleep=delays.append)
    assert calls == 3
    assert delays == [1.0, 5.0]


def test_recovered_rate_limit_is_logged_without_request_details(caplog):
    request = httpx.Request("POST", "https://private-server.example/v1")
    response = httpx.Response(429, request=request)
    calls = 0

    class Completions:
        def create(self, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise openai.RateLimitError(
                    "secret diagnostic", response=response, body=None
                )
            return _response("recovered")

    client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
    result = request_generation(
        client, _config(), "prompt", attempts=2, sleep=lambda _: None
    )
    assert result.response == "recovered"
    assert "HTTP 429 on attempt 1/2" in caplog.text
    assert "secret diagnostic" not in caplog.text
    assert "private-server" not in caplog.text


def test_classifies_non_transient_api_error_without_exposing_message():
    request = httpx.Request("POST", "https://private-server.example/v1")
    response = httpx.Response(401, request=request)
    error = openai.AuthenticationError(
        "secret diagnostic", response=response, body=None
    )

    class Completions:
        def create(self, **kwargs):
            raise error

    client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
    with pytest.raises(APIRequestError) as captured:
        generate_candidate(client, _config(), "prompt", attempts=3)
    assert "AuthenticationError" in str(captured.value)
    assert "secret diagnostic" not in str(captured.value)
    assert "private-server" not in str(captured.value)
