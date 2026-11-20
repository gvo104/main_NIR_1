"""ERA-like, leak-resistant prompts for one-parent program generation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date
from typing import Any

TASK_CONTRACT = """You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly US influenza hospital admissions.

The program is evaluated independently at 35 rolling forecast origins. At each origin it receives only:
- ./input/history.csv with columns date,admissions;
- ./input/task.json with issue_date, reference_date, and target_end_date.

It must write exactly one finite nonnegative numeric forecast to ./working/prediction.json as {\"prediction\": number}. The score is mean absolute error (MAE) over all origins; lower is better. A candidate receives no MAE unless all 35 origins succeed.

history.csv contains only observations published by issue_date. Dates are authoritative and the history can contain large seasonal gaps. The last row is not necessarily the week before target_end_date, and row offsets such as n-52 are not calendar-year lags unless dates prove that they are. Align every forecast to target_end_date from task.json and never use future observations.

The sandbox has no network or secrets. Available packages are the Python standard library, NumPy, pandas, scikit-learn, SciPy, statsmodels, XGBoost, and LightGBM. Keep execution deterministic and comfortably below 120 seconds for one origin."""

RESPONSE_CONTRACT = """Return exactly one fenced Python code block and no prose outside it. The block must contain the complete runnable program, including imports. Begin the program with a short module docstring explaining the chosen modelling improvement."""


def build_data_overview(dataset: Any) -> dict[str, Any]:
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

    return {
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


def prompt_template(*, profile: str, data_overview: Mapping[str, Any]) -> str:
    if profile != "era-v2":
        raise ValueError("only the era-v2 prompt profile is supported for new trees")
    return (
        "\n\n".join(
            (
                "# Problem and execution contract",
                TASK_CONTRACT,
                "# Released data overview",
                render_data_overview(data_overview),
                "# Selected parent",
                "The concrete request supplies one parent program and its aggregate validation MAE.",
                "# Response format",
                RESPONSE_CONTRACT,
            )
        ).strip()
        + "\n"
    )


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
) -> str:
    if profile != "era-v2":
        raise ValueError("only the era-v2 prompt profile is supported for new trees")
    if operator not in {"improve", "debug"}:
        raise ValueError("operator must be improve or debug")
    if not sample_id:
        raise ValueError("sample_id must be non-empty")

    sections = [
        "# Problem and execution contract",
        TASK_CONTRACT,
        "# Released data overview",
        render_data_overview(data_overview),
        "# Independent sample",
        (
            f"sample_id: {sample_id}. This identifier only prevents response caching; "
            "it does not prescribe a modelling direction. Independently choose the most "
            "promising improvement to the selected parent."
        ),
    ]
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
            RESPONSE_CONTRACT,
        ]
    )
    return "\n\n".join(part for part in sections if part).strip() + "\n"
