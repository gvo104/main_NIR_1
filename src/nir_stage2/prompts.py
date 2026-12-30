"""ERA-like, leak-resistant prompts for one-parent program generation."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import date, timedelta
from typing import Any
import json

from nir_stage1.prepare import REGION_NAMES

from .config import (
    CONTROL_CASE_REVISION,
    CONTROL_CASE_REVISIONS,
    ROOT_ANALYSIS_REVISION,
)
from .prompt_files import load_prompt

TASK_CONTRACT = load_prompt("task.md")
RESPONSE_CONTRACT = load_prompt("generator.md")
FLEXIBLE_RESPONSE_CONTRACT = load_prompt("generator_flexible.md")
TARGET_LAG_COUNTS = "validation_target_lag_counts"
LAG_AWARE_REVISIONS = ("flexible-v2", "flexible-v3", *CONTROL_CASE_REVISIONS)
CONTROL_CASES = "forecast_check_cases"
ROOT_ANALYSIS_HISTORIES = "root_analysis_histories"
RESPONSE_CONTRACTS = {
    "current": RESPONSE_CONTRACT,
    "revised": load_prompt("generator_revised.md"),
    "revised-v2": load_prompt("generator_revised_v2.md"),
    "flexible": FLEXIBLE_RESPONSE_CONTRACT,
    "flexible-v2": FLEXIBLE_RESPONSE_CONTRACT,
    "flexible-v3": FLEXIBLE_RESPONSE_CONTRACT,
    CONTROL_CASE_REVISION: FLEXIBLE_RESPONSE_CONTRACT,
    ROOT_ANALYSIS_REVISION: load_prompt("generator_root_analysis.md"),
}
LEGACY_RESPONSE_CONTRACT = load_prompt("legacy/generator.md")


def build_data_overview(
    dataset: Any,
    *,
    include_lag_counts: bool = False,
    include_control_cases: bool = False,
    include_root_analysis: bool = False,
) -> dict[str, Any]:
    """Build a deterministic preview from released inputs without validation truth."""

    folds = dataset.folds("validation")
    if not folds:
        raise ValueError("validation folds are empty")
    first = folds[0]
    history = list(first.history)
    if not history:
        raise ValueError("first validation history is empty")
    gaps = [
        (current[0] - previous[0]).days
        for previous, current in zip(history, history[1:], strict=False)
        if (current[0] - previous[0]).days > 7
    ]
    target_lags = [(fold.target_end_date - fold.history[-1][0]).days for fold in folds]

    def row(value: tuple[date, int]) -> dict[str, str | int]:
        return {"date": value[0].isoformat(), "admissions": value[1]}

    overview = {
        "source": "first validation origin; released history only",
        "columns": {"date": "Saturday date", "admissions": "nonnegative integer"},
        "first_origin": {
            "issue_date": first.issue_date.isoformat(),
            "reference_date": first.reference_date.isoformat(),
            "target_end_date": first.target_end_date.isoformat(),
            "history_rows": len(history),
            "history_start": history[0][0].isoformat(),
            "history_end": history[-1][0].isoformat(),
        },
        "sample_rows": [row(value) for value in history[:3] + history[-3:]],
        "calendar_gaps_over_one_week": len(gaps),
        "largest_calendar_gap_days": max(gaps, default=7),
        "validation_history_rows_min": min(len(fold.history) for fold in folds),
        "validation_history_rows_max": max(len(fold.history) for fold in folds),
        "maximum_target_to_last_observation_lag_days": max(target_lags),
    }
    if getattr(dataset, "location", "US") != "US":
        overview["location"] = dataset.location
    if include_lag_counts:
        overview[TARGET_LAG_COUNTS] = [
            {"days": days, "weeks": weeks}
            for days, weeks in sorted(Counter(target_lags).items())
        ]
    if include_control_cases:
        cases = {}
        histories = {}
        for case_id, lag in (
            ("short_lag", min(target_lags)),
            ("long_lag", max(target_lags)),
        ):
            fold = folds[target_lags.index(lag)]
            last_date = fold.history[-1][0]
            rows = dict(fold.history)
            anchor_dates = (
                fold.target_end_date - timedelta(weeks=52),
                last_date - timedelta(weeks=52),
            )
            cases[case_id] = {
                "issue_date": fold.issue_date.isoformat(),
                "target_end_date": fold.target_end_date.isoformat(),
                "target_lag_days": lag,
                "history_rows": len(rows),
                "recent_rows": [row(value) for value in fold.history[-6:]],
                "calendar_rows": [
                    row((d, rows[d])) for d in dict.fromkeys(anchor_dates) if d in rows
                ],
            }
            if include_root_analysis:
                histories[case_id] = "date,admissions\n" + "\n".join(
                    f"{d.isoformat()},{value}" for d, value in fold.history
                )
        overview[CONTROL_CASES] = cases
        if include_root_analysis:
            overview[ROOT_ANALYSIS_HISTORIES] = histories
    return overview


def task_contract(overview):
    location = overview.get("location", "US")
    if location in REGION_NAMES:
        return TASK_CONTRACT.replace(
            "weekly US influenza", f"weekly {REGION_NAMES[location]} influenza"
        )
    return TASK_CONTRACT


def render_data_overview(overview: Mapping[str, Any]) -> str:
    origin = overview["first_origin"]
    rows = "\n".join(
        f"- {row['date']},{row['admissions']}" for row in overview["sample_rows"]
    )
    return f"""history.csv columns: date (Saturday), admissions (nonnegative integer)
Representative released history at the first validation origin:
- issue_date: {origin['issue_date']}
- reference_date: {origin['reference_date']}
- target_end_date: {origin['target_end_date']}
- rows: {origin['history_rows']}
- date range: {origin['history_start']} through {origin['history_end']}

Representative history.csv rows:
{rows}

Across validation inputs, history length ranges from {overview['validation_history_rows_min']} to {overview['validation_history_rows_max']} rows. The largest calendar gap is {overview['largest_calendar_gap_days']} days, and the last released observation can lag target_end_date by up to {overview['maximum_target_to_last_observation_lag_days']} days. These are input-availability facts, not target values."""


def _fenced_block(value: str, language: str) -> str:
    fence = "```"
    while fence in value:
        fence += "`"
    return f"{fence}{language}\n{value.rstrip()}\n{fence}"


def prompt_template(
    *,
    profile: str,
    data_overview: Mapping[str, Any],
    response_contract: str | None = None,
    revision: str = "current",
) -> str:
    if profile not in {"era-v2", "era-v3-planned"}:
        raise ValueError("unsupported prompt profile")
    return (
        "\n\n".join(
            (
                "# Problem and execution contract",
                task_contract(data_overview),
                "# Released data overview",
                render_data_overview(data_overview),
                (
                    "# Candidate context"
                    if revision == ROOT_ANALYSIS_REVISION
                    else "# Selected parent"
                ),
                (
                    "The concrete request supplies one parent program and its aggregate validation MAE."
                    if profile == "era-v2"
                    else (
                        "The concrete request supplies one frozen direction. Initial directions use a shared analysis of the released data. Later directions use the selected parent's program and result."
                        if revision == ROOT_ANALYSIS_REVISION
                        else "The concrete request supplies one parent, its result and exactly one frozen planner direction. Follow that direction independently; do not request sibling results."
                    )
                ),
                "# Response format",
                RESPONSE_CONTRACT if response_contract is None else response_contract,
            )
        ).strip()
        + "\n"
    )


def response_contract_for_template(
    template: str,
    *,
    profile: str,
    data_overview: Mapping[str, Any],
    revision: str = "current",
) -> str:
    """Resume a known prompt version without rewriting the existing run."""
    contracts = (
        (RESPONSE_CONTRACTS[revision],)
        if revision != "current"
        else (RESPONSE_CONTRACT, LEGACY_RESPONSE_CONTRACT)
    )
    for contract in contracts:
        if template == prompt_template(
            profile=profile,
            data_overview=data_overview,
            response_contract=contract,
            revision=revision,
        ):
            return contract
    raise ValueError("checkpoint prompt template changed")


def build_prompt(
    *,
    profile: str,
    operator: str,
    parent_code: str,
    sample_id: str,
    data_overview: Mapping[str, Any],
    parent_validation: Mapping[str, object],
    parent_response: str = "",
    error_messages: Sequence[str] = (),
    direction: Mapping[str, Any] | None = None,
    response_contract: str | None = None,
    root_analysis: str | None = None,
) -> str:
    if profile not in {"era-v2", "era-v3-planned"}:
        raise ValueError("unsupported prompt profile")
    if (profile == "era-v3-planned") != (direction is not None):
        raise ValueError("planned profile requires exactly one direction")
    if operator not in {"draft", "improve", "debug"}:
        raise ValueError("operator must be draft, improve or debug")
    if (operator == "draft") != (root_analysis is not None) or (
        operator == "draft" and direction is None
    ):
        raise ValueError("a draft requires an initial direction and the root analysis")
    if not sample_id:
        raise ValueError("sample_id must be non-empty")

    if operator == "draft":
        sample = (
            f"sample_id: {sample_id}. Implement the selected planner direction "
            "as a standalone initial model."
        )
    elif direction is not None:
        sample = (
            f"sample_id: {sample_id}. Implement the selected planner direction from the supplied parent. "
            "Your module docstring must explain the actual implementation and any necessary deviation."
        )
    else:
        sample = (
            f"sample_id: {sample_id}. This identifier only prevents response caching; "
            "it does not prescribe a modelling direction. Independently choose the most "
            "promising improvement to the selected parent."
        )
    sections = [
        "# Problem and execution contract",
        task_contract(data_overview),
        "# Released data overview",
        render_data_overview(data_overview),
        "# Independent sample",
        sample,
    ]
    if root_analysis is not None:
        sections.extend(
            [
                "# Shared analysis of the released data",
                _fenced_block(root_analysis, "text"),
            ]
        )
    if direction is not None:
        sections.extend(
            [
                "# Selected planner direction",
                _fenced_block(json.dumps(dict(direction), ensure_ascii=False), "json"),
            ]
        )
        if CONTROL_CASES in data_overview:
            case_id = direction["check"]["case_id"]
            case = data_overview[CONTROL_CASES][case_id]
            sections.extend(
                (
                    "# Selected forecast check input",
                    _fenced_block(json.dumps(case, ensure_ascii=False), "json"),
                )
            )
            if operator == "draft":
                sections.extend(
                    (
                        "# Complete released history for the selected check",
                        _fenced_block(
                            data_overview[ROOT_ANALYSIS_HISTORIES][case_id], "csv"
                        ),
                    )
                )
    if operator == "draft":
        sections.extend(
            (
                "# Response format",
                RESPONSE_CONTRACT if response_contract is None else response_contract,
            )
        )
        return "\n\n".join(sections).strip() + "\n"
    if operator == "improve":
        mae = parent_validation.get("mae")
        successes = parent_validation.get("successful_weeks")
        total = parent_validation.get("total_weeks")
        if mae is None:
            raise ValueError("an improve parent must have MAE")
        sections.extend(
            [
                "# Selected parent result",
                (
                    f"Validation succeeded on {successes}/{total} origins. "
                    f"Parent MAE: {mae}. Lower is better."
                ),
                "Generate one new program that you expect to improve this parent.",
            ]
        )
    else:
        category = parent_validation.get("error_category", "unknown")
        unique_messages = []
        for message in error_messages:
            compact = str(message).strip()[:2000]
            if compact and compact not in unique_messages:
                unique_messages.append(compact)
            if len(unique_messages) == 3:
                break
        detail = "\n".join(f"- {message}" for message in unique_messages)
        sections.extend(
            [
                "# Selected parent failure",
                f"Failure category: {category}.",
                detail or "- No additional execution message was available.",
                "Repair the selected parent while preserving the required interface.",
            ]
        )

    source = parent_code.strip() or parent_response.strip()
    source_kind = "implementation" if parent_code.strip() else "raw response"
    source_language = "python" if parent_code.strip() else "text"
    sections.extend(
        [
            f"# Selected parent {source_kind}",
            _fenced_block(
                source or "No valid program was extracted from the parent response.",
                source_language,
            ),
            "# Response format",
            RESPONSE_CONTRACT if response_contract is None else response_contract,
        ]
    )
    return "\n\n".join(part for part in sections if part).strip() + "\n"
