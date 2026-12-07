from __future__ import annotations

import json
import re

import pytest

from nir_stage1.prepare import load_verified_dataset
from nir_stage2.generator import parse_candidate_response
from nir_stage2.planning import parse_directions
from nir_stage2.planner_prompts import PLANNER_INSTRUCTION
from nir_stage2.prompt_files import load_prompt
from nir_stage2.prompts import (
    LEGACY_RESPONSE_CONTRACT,
    RESPONSE_CONTRACT,
    TASK_CONTRACT,
    build_data_overview,
    build_prompt,
    prompt_template,
    response_contract_for_template,
)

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


def test_external_prompts_have_parseable_response_examples_and_length_guidance():
    assert TASK_CONTRACT == load_prompt("task.md")
    assert RESPONSE_CONTRACT == load_prompt("generator.md")
    assert PLANNER_INSTRUCTION == load_prompt("planner.md")
    assert "200 lines" in RESPONSE_CONTRACT and "12000 characters" in RESPONSE_CONTRACT
    assert "6000 characters" in PLANNER_INSTRUCTION
    assert "3000 characters" in PLANNER_INSTRUCTION
    example_start = PLANNER_INSTRUCTION.index(
        "\n{\n", PLANNER_INSTRUCTION.index("Response structure example")
    )
    example, _ = json.JSONDecoder().raw_decode(
        PLANNER_INSTRUCTION[example_start:].lstrip()
    )
    directions = parse_directions(json.dumps(example), count=2, parent_id="n000")
    assert len(directions) == 2
    block = re.search(r"```python\n.*?\n```", RESPONSE_CONTRACT, re.DOTALL)[0]
    plan, code = parse_candidate_response(block)
    assert plan and '"working/prediction.json"' in code
    assert "placeholders" in RESPONSE_CONTRACT


@pytest.mark.parametrize("profile", ["era-v2", "era-v3-planned"])
@pytest.mark.parametrize("contract", [RESPONSE_CONTRACT, LEGACY_RESPONSE_CONTRACT])
def test_saved_prompt_versions_are_recognized_exactly(profile, contract):
    overview = _overview()
    template = prompt_template(
        profile=profile, data_overview=overview, response_contract=contract
    )
    assert (
        response_contract_for_template(
            template, profile=profile, data_overview=overview
        )
        == contract
    )
    with pytest.raises(ValueError, match="prompt template changed"):
        response_contract_for_template(
            template + "modified", profile=profile, data_overview=overview
        )
