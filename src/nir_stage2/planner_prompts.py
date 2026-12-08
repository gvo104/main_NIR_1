"""Versioned planning prompt, separate from executable code generation."""

import json

from .prompts import TASK_CONTRACT, _fenced_block, render_data_overview

from .prompt_files import load_prompt

PLANNER_INSTRUCTION = load_prompt("planner.md")
PLANNER_INSTRUCTIONS = {
    "current": PLANNER_INSTRUCTION,
    "revised": load_prompt("planner_revised.md"),
    "revised-v2": load_prompt("planner_revised_v2.md"),
    "flexible": load_prompt("planner_flexible.md"),
}
LEGACY_PLANNER_INSTRUCTION = load_prompt("legacy/planner_1600.md")
SUPPORTED_PLANNER_INSTRUCTIONS = {
    PLANNER_INSTRUCTION,
    LEGACY_PLANNER_INSTRUCTION,
    load_prompt("legacy/planner_3000.md"),
}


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
    return (
        "\n\n".join(
            (
                "# Planning contract",
                instruction,
                f"K = {count}",
                "# Task",
                TASK_CONTRACT,
                "# Released inputs",
                render_data_overview(overview),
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
