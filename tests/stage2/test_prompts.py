from __future__ import annotations

from nir_stage2.prompts import build_prompt

PARENT = "from pathlib import Path\nPath('working/prediction.json').write_text('{\"prediction\": 1}')\n"


def test_improve_prompt_contains_only_aggregate_parent_result():
    prompt = build_prompt(
        operator="improve",
        parent_code=PARENT,
        child_index=1,
        parent_validation={
            "mae": 12.5,
            "successful_weeks": 35,
            "total_weeks": 35,
            "forbidden_truth": 987654,
        },
    )
    assert "Overall MAE: 12.5" in prompt
    assert "35/35" in prompt
    assert "987654" not in prompt
    assert PARENT.strip() in prompt


def test_debug_prompt_has_three_unique_truncated_errors():
    prompt = build_prompt(
        operator="debug",
        parent_code="",
        parent_response="bad model response",
        child_index=0,
        parent_validation={"error_category": "execution", "mae": None},
        error_messages=["first", "first", "second", "third", "fourth"],
    )
    assert "Failure category: execution" in prompt
    assert prompt.count("- first") == 1
    assert "- second" in prompt and "- third" in prompt
    assert "fourth" not in prompt
    assert "bad model response" in prompt
