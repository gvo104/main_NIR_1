from __future__ import annotations

from nir_stage1.prepare import load_verified_dataset
from nir_stage2.prompts import build_data_overview, build_prompt, prompt_template

PARENT = """\
\"\"\"Forecast the last published observation.\"\"\"
from pathlib import Path
Path("working/prediction.json").write_text('{"prediction": 1}')
"""


def _overview():
    return build_data_overview(load_verified_dataset())


def test_data_overview_uses_only_released_input_facts():
    overview = _overview()

    assert overview["source"] == "first validation origin; released history only"
    assert overview["first_origin"]["history_rows"] > 0
    assert overview["sample_rows"]
    assert "truth" not in repr(overview).lower()
    assert "absolute_error" not in repr(overview).lower()


def test_improve_prompt_is_detailed_but_contains_only_aggregate_parent_result():
    overview = _overview()
    prompt = build_prompt(
        profile="era-v2",
        operator="improve",
        parent_code=PARENT,
        sample_id="n001",
        data_overview=overview,
        parent_validation={
            "mae": 12.5,
            "successful_weeks": 35,
            "total_weeks": 35,
            "forbidden_truth": 987654,
        },
    )

    assert "Parent MAE: 12.5" in prompt
    assert "35/35" in prompt
    assert "987654" not in prompt
    assert PARENT.strip() in prompt
    assert "target_end_date" in prompt
    assert "large seasonal gaps" in prompt
    assert "last row is not necessarily" in prompt
    assert "Return exactly one fenced Python code block" in prompt


def test_siblings_receive_the_same_stochastic_request_except_sample_id():
    overview = _overview()
    validation = {"mae": 12.5, "successful_weeks": 35, "total_weeks": 35}
    first = build_prompt(
        profile="era-v2",
        operator="improve",
        parent_code=PARENT,
        sample_id="n001",
        data_overview=overview,
        parent_validation=validation,
    )
    second = build_prompt(
        profile="era-v2",
        operator="improve",
        parent_code=PARENT,
        sample_id="n002",
        data_overview=overview,
        parent_validation=validation,
    )

    assert first.replace("n001", "SAMPLE") == second.replace("n002", "SAMPLE")
    for prescribed_direction in ("ARIMA", "Prophet", "random forest", "rolling mean"):
        assert prescribed_direction not in first


def test_debug_prompt_has_three_unique_errors_and_parent_response():
    prompt = build_prompt(
        profile="era-v2",
        operator="debug",
        parent_code="",
        parent_response="bad model response",
        sample_id="n004",
        data_overview=_overview(),
        parent_validation={"error_category": "execution", "mae": None},
        error_messages=["first", "first", "second", "third", "fourth"],
    )

    assert "Failure category: execution" in prompt
    assert prompt.count("- first") == 1
    assert "- second" in prompt and "- third" in prompt
    assert "fourth" not in prompt
    assert "bad model response" in prompt


def test_prompt_template_has_no_parent_result_or_sample_identifier():
    template = prompt_template(profile="era-v2", data_overview=_overview())

    assert "concrete request supplies one parent" in template
    assert "sample_id:" not in template
    assert "Parent MAE:" not in template
