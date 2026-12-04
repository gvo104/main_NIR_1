from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest

from nir_stage0.config import LLMConfig
from nir_stage0.llm_client import (
    ReasoningBudgetExhaustedError,
    TOOL_NAME,
    create_openai_client,
    extract_reasoning_content,
    extract_reasoning_tokens,
    run_chat_smoke,
    run_tool_smoke,
)

CONFIG = LLMConfig(
    api_token="test-token",
    base_url="https://llm.example.test/v1",
    llm_model="qwen3.8-27b",
    max_tokens=512,
    temperature=0.7,
)


def _response(message, *, finish_reason="stop"):
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 1,
            "model": CONFIG.llm_model,
            "choices": [
                {"index": 0, "message": message, "finish_reason": finish_reason}
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
        },
    )


def test_chat_request_contract():
    captured = {}

    def handler(request):
        captured["authorization"] = request.headers["authorization"]
        captured["body"] = json.loads(request.content)
        return _response({"role": "assistant", "content": "I am a test model."})

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = create_openai_client(CONFIG, http_client=http_client)

    assert run_chat_smoke(client, CONFIG) == "I am a test model."
    assert captured["authorization"] == "Bearer test-token"
    assert captured["body"]["model"] == CONFIG.llm_model
    assert captured["body"]["max_tokens"] == 512
    assert captured["body"]["temperature"] == 0.7
    assert captured["body"]["reasoning_effort"] == "low"
    assert captured["body"]["messages"][0]["role"] == "user"


def test_forced_tool_call_contract():
    captured = {}

    def handler(request):
        captured["body"] = json.loads(request.content)
        return _response(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call-test",
                        "type": "function",
                        "function": {
                            "name": TOOL_NAME,
                            "arguments": '{"answer":"tools work"}',
                        },
                    }
                ],
            }
        )

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = create_openai_client(CONFIG, http_client=http_client)

    assert run_tool_smoke(client, CONFIG) == {"answer": "tools work"}
    assert captured["body"]["tool_choice"]["function"]["name"] == TOOL_NAME
    assert captured["body"]["tools"][0]["function"]["name"] == TOOL_NAME
    assert captured["body"]["reasoning_effort"] == "low"


def test_reasoning_only_response_has_distinct_error_category():
    def handler(request):
        del request
        return _response(
            {
                "role": "assistant",
                "content": None,
                "reasoning_content": "unfinished reasoning",
            },
            finish_reason="length",
        )

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = create_openai_client(CONFIG, http_client=http_client)

    with pytest.raises(ReasoningBudgetExhaustedError, match="reasoning budget"):
        run_chat_smoke(client, CONFIG)


def test_object_reasoning_request_uses_provider_extra_body():
    captured = {}
    config = replace(CONFIG, provider="routerai", reasoning_api="object")

    def handler(request):
        captured["body"] = json.loads(request.content)
        return _response({"role": "assistant", "content": "ok"})

    client = create_openai_client(
        config, http_client=httpx.Client(transport=httpx.MockTransport(handler))
    )

    assert run_chat_smoke(client, config) == "ok"
    assert captured["body"]["reasoning"] == {"effort": "low"}
    assert "reasoning_effort" not in captured["body"]


def test_none_reasoning_request_omits_reasoning_parameters():
    captured = {}
    config = replace(CONFIG, reasoning_api="none", reasoning_effort="none")

    def handler(request):
        captured["body"] = json.loads(request.content)
        return _response({"role": "assistant", "content": "ok"})

    client = create_openai_client(
        config, http_client=httpx.Client(transport=httpx.MockTransport(handler))
    )

    assert run_chat_smoke(client, config) == "ok"
    assert "reasoning_effort" not in captured["body"]
    assert "reasoning" not in captured["body"]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("reasoning_content", "first"),
        ("reasoning", {"summary": "second"}),
        ("reasoning_details", [{"text": "third"}]),
    ],
)
def test_normalizes_provider_reasoning_fields(field, value):
    message = SimpleNamespace(model_extra={field: value})

    assert extract_reasoning_content(message)


def test_extracts_reasoning_tokens_from_completion_details():
    usage = SimpleNamespace(
        completion_tokens_details=SimpleNamespace(reasoning_tokens=17)
    )

    assert extract_reasoning_tokens(usage) == 17
