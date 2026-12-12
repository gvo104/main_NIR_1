"""Versioned planning prompt, separate from executable code generation."""

import json

from .config import (
    CONTROL_CASE_REVISION,
    CONTROL_CASE_REVISIONS,
    ROOT_ANALYSIS_REVISION,
)
from .prompt_files import load_prompt
from .prompts import (
    CONTROL_CASES,
    LAG_AWARE_REVISIONS,
    ROOT_ANALYSIS_HISTORIES,
    TARGET_LAG_COUNTS,
    task_contract,
    _fenced_block,
    render_data_overview,
)

PLANNER_INSTRUCTION = load_prompt("planner.md")
ROOT_PLANNER_INSTRUCTION = load_prompt("planner_root_analysis.md")
CONTROL_CASE_INSTRUCTION = load_prompt("planner_flexible_cases.md")
PLANNER_INSTRUCTIONS = {
    "current": PLANNER_INSTRUCTION,
    "revised": load_prompt("planner_revised.md"),
    "revised-v2": load_prompt("planner_revised_v2.md"),
    "flexible": load_prompt("planner_flexible.md"),
    "flexible-v2": load_prompt("planner_flexible_v2.md"),
    "flexible-v3": load_prompt("planner_flexible_v3.md"),
    CONTROL_CASE_REVISION: CONTROL_CASE_INSTRUCTION,
    ROOT_ANALYSIS_REVISION: CONTROL_CASE_INSTRUCTION,
}
LEGACY_PLANNER_INSTRUCTION = load_prompt("legacy/planner_1600.md")
SUPPORTED_PLANNER_INSTRUCTIONS = {
    PLANNER_INSTRUCTION,
    LEGACY_PLANNER_INSTRUCTION,
    load_prompt("legacy/planner_3000.md"),
}


def _released_inputs(overview, *, lag_counts, control_cases):
    released_inputs = render_data_overview(overview)
    if lag_counts:
        counts = ", ".join(
            f"{item['days']} days ({item['weeks']} origins)"
            for item in overview[TARGET_LAG_COUNTS]
        )
        released_inputs += (
            "\n\nValidation origins by lag from the latest released observation "
            f"to target_end_date: {counts}."
        )
    if control_cases:
        released_inputs += "\n\n# Fixed forecast inputs\n" + _fenced_block(
            json.dumps(overview[CONTROL_CASES], ensure_ascii=False), "json"
        )
    return released_inputs


def build_root_planner_prompt(*, overview, count, instruction):
    return (
        "\n\n".join(
            [
                "# Planning contract",
                instruction,
                f"K = {count}",
                "# Task",
                task_contract(overview),
                "# Released inputs",
                _released_inputs(overview, lag_counts=True, control_cases=True),
                *(
                    f"# Complete released history for {case_id}\n"
                    + _fenced_block(csv_history, "csv")
                    for case_id, csv_history in overview[
                        ROOT_ANALYSIS_HISTORIES
                    ].items()
                ),
            ]
        )
        + "\n"
    )


def build_planner_prompt(
    *,
    overview,
    parent_code,
    parent_response,
    validation,
    history,
    count,
    instruction=PLANNER_INSTRUCTION,
):
    result = {
        key: validation.get(key)
        for key in (
            "mae",
            "status",
            "successful_weeks",
            "total_weeks",
            "error_category",
        )
    }
    result["error_messages"] = [
        str(x)[:2000] for x in validation.get("error_messages", [])[:3]
    ]
    source = parent_code or parent_response or "No valid program was returned."
    released_inputs = _released_inputs(
        overview,
        lag_counts=any(
            instruction == PLANNER_INSTRUCTIONS[revision]
            for revision in LAG_AWARE_REVISIONS
        ),
        control_cases=any(
            instruction == PLANNER_INSTRUCTIONS[revision]
            for revision in CONTROL_CASE_REVISIONS
        ),
    )
    return (
        "\n\n".join(
            (
                "# Planning contract",
                instruction,
                f"K = {count}",
                "# Task",
                task_contract(overview),
                "# Released inputs",
                released_inputs,
                "# Ancestor path ending at the selected parent",
                _fenced_block(json.dumps(history, ensure_ascii=False), "json"),
                "# Selected parent result",
                _fenced_block(json.dumps(result, ensure_ascii=False), "json"),
                "# Selected parent source",
                _fenced_block(source, "python" if parent_code else "text"),
            )
        )
        + "\n"
    )
