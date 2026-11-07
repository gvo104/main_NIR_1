"""Leak-resistant prompts for improving or debugging one parent program."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

TASK_CONTRACT = """Create a single-file Python program for one-week-ahead point forecasting of weekly US influenza hospital admissions.
At runtime the program receives only ./input/history.csv with columns date,admissions and ./input/task.json with issue_date, reference_date, and target_end_date.
It must write exactly one finite nonnegative numeric prediction to ./working/prediction.json as {\"prediction\": number}.
The program runs independently for each origin. It must not use network access, hidden files, validation targets, or any future observations.
Available packages are the Python standard library, NumPy, pandas, scikit-learn, SciPy, statsmodels, XGBoost, and LightGBM.
Keep execution deterministic and comfortably below 120 seconds for one origin."""

RESPONSE_CONTRACT = """Return a concise 3-5 sentence implementation plan followed by exactly one fenced Python code block. Do not add text after the code block."""


def _code_block(code: str) -> str:
    return f"```python\n{code.rstrip()}\n```"


def build_prompt(
    *,
    operator: str,
    parent_code: str,
    child_index: int,
    parent_validation: Mapping[str, object],
    parent_response: str = "",
    error_messages: Sequence[str] = (),
) -> str:
    if operator not in {"improve", "debug"}:
        raise ValueError("operator must be improve or debug")
    if child_index < 0:
        raise ValueError("child_index must be nonnegative")

    sections = [
        "# Task",
        TASK_CONTRACT,
        "# Candidate variant",
        f"This is independent child variant {child_index + 1} of the selected parent.",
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
                f"Validation completed successfully on {successes}/{total} origins. Overall MAE: {mae}.",
                "Propose one atomic modelling improvement. Do not reproduce a sibling or use information from any other branch.",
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
                "Repair the selected parent while preserving the required input and output interface.",
            ]
        )

    source = parent_code.strip() or parent_response.strip()
    sections.extend(
        [
            "# Selected parent implementation",
            _code_block(
                source or "# No valid program was extracted from the parent response."
            ),
            "# Response format",
            RESPONSE_CONTRACT,
        ]
    )
    return "\n\n".join(part for part in sections if part).strip() + "\n"
