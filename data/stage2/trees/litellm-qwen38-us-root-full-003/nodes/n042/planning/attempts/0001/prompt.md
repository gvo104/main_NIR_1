# Planning contract

Select K independently implementable directions for the supplied parent. Base the selection on the released data, the parent's code and aggregate score, and the ancestor path. A score difference is evidence about overall performance, not about why or on which dates a method failed.

For a successful parent, compare plausible predictive signals and assumptions before selecting the directions. Ask what information the parent discards and which methods could use it at the measured lead times. Prefer alternatives whose core forecast mechanisms differ when supported by the inputs. A change to a window, weight, or switch between the same estimates is a refinement. Retain refinements with a concrete expected benefit. For a failed parent, propose repairs to the failing operation that preserve its interface and intended method.

Use only rows released by the issue date. Resolve dates and horizons on the calendar. For a learned method, state how historical training features match the information and horizon available at forecast time. Provide a fallback for missing prerequisites, including zero denominators whenever relevant.

Each direction must use one supplied fixed input as its check. Use its case ID and list one to three distinct observation dates shown in its recent or calendar rows. These dates must be available to the forecast on that input. State the expected branch or a verifiable result on that case. Use the actual dates and values in the supplied cases. Prefer a branch or invariant when exact forecast arithmetic is cumbersome. Do not invent a separate dated example.

Return only one JSON object with the top-level key "directions" containing exactly K elements. Each element must have exactly the following fields:

```json
{
  "title": "<short name>",
  "hypothesis": "<signal, expected effect and when>",
  "rationale": "<one observation from the supplied context>",
  "implementation_instructions": "<steps, required inputs and fallback>",
  "check": {
    "case_id": "<short_lag or long_lag>",
    "observation_dates": ["<YYYY-MM-DD from that case>"],
    "expected": "<one short statement of branch or expected result>"
  }
}
```

Keep the directions concise. Each text field has a 3000-character limit, except titles (120) and the check expectation (400). Output the final object directly, without a Markdown fence.

K = 2

# Task

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly US influenza hospital admissions.

The program is evaluated independently at 35 rolling forecast origins. At each origin it receives only:
- ./input/history.csv with columns date,admissions;
- ./input/task.json with issue_date, reference_date, and target_end_date.

It must write exactly one finite nonnegative numeric forecast to ./working/prediction.json as {"prediction": number}. The score is mean absolute error (MAE) over all origins; lower is better. A candidate receives no MAE unless all 35 origins succeed.

history.csv contains only observations published by issue_date. Dates are authoritative and the history can contain large seasonal gaps. The last row is not necessarily the week before target_end_date, and row offsets such as n-52 are not calendar-year lags unless dates prove that they are. Align every forecast to target_end_date from task.json and never use future observations.

The sandbox has no network or secrets. Available packages are the Python standard library, NumPy, pandas, scikit-learn, SciPy, statsmodels, XGBoost, and LightGBM. Keep execution deterministic and comfortably below 120 seconds for one origin.

# Released inputs

history.csv columns: date (Saturday), admissions (nonnegative integer)
Representative released history at the first validation origin:
- issue_date: 2024-09-25
- reference_date: 2024-09-28
- target_end_date: 2024-10-05
- rows: 83
- date range: 2022-10-01 through 2024-04-27

Representative history.csv rows:
- 2022-10-01,891
- 2022-10-08,1276
- 2022-10-15,1618
- 2024-04-13,3957
- 2024-04-20,2860
- 2024-04-27,2337

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 6332.714285714285, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 12079.371428571429, "summary": "Averaging the same calendar week across all available years smooths out year-to-year magnitude variation and provides a robust seasonal baseline. Most useful when the current season's trajectory is  | Multi-year Seasonal Mean: same calendar week across all available years.\n\nMechanism:\n  For k = 1, 2, 3, ...:\n    anchor_k = target_end_date - 364*k days (preserves Saturday alignment)\n    Find the o"}, {"node_id": "n009", "status": "PASS", "mae": 13439.066696423635, "summary": "A recency-weighted average of the most recent observations (exponential decay, half-life 4 weeks) provides a robust level estimate that outperforms both pure persistence and distant seasonal analogu | Exponentially weighted recent average (uniform across lags).\n\nMechanism:\n  1. Read task.json and history.csv. Sort by date.\n  2. Take the last N = min(12, len(df)) observations.\n  3. Assign exponent"}, {"node_id": "n020", "status": "PASS", "mae": 6916.392152677833, "summary": "When the latest released observation is 14 days before target_end_date, the last admission count is the strongest one-week signal. Using it instead of the parent's 12-week half-life-4 EW average sho | Short-lag persistence with EW fallback.\n\nMechanism:\n  1. Read task.json and history.csv. Parse dates, sort by date.\n  2. Filter: keep only rows with date <= issue_date and date < target_end_date.\n  "}, {"node_id": "n042", "status": "PASS", "mae": 6332.714285714285, "summary": "Removing the EW fallback branch and using the last observation value for every origin will reduce MAE to approximately 6332, matching n000's score. The EW average of spring values for the 7 long-lag | Pure persistence for all origins.\n\nMechanism:\n  1. Read task.json and history.csv. Parse dates, sort by date.\n  2. Filter: keep only rows with date <= issue_date and date < target_end_date.\n  3. If "}]
```

# Selected parent result

```json
{"mae": 6332.714285714285, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Pure persistence for all origins.

Mechanism:
  1. Read task.json and history.csv. Parse dates, sort by date.
  2. Filter: keep only rows with date <= issue_date and date < target_end_date.
  3. If no rows remain, write prediction 0.0.
  4. Let y_last = admissions of the last row.
  5. forecast = y_last (always, regardless of gap_days).
  6. Clip to max(0, forecast), replace nonfinite with 0.0.
  7. Write prediction.json.

Applicability:
  The EW fallback branch used by the parent (triggered when gap_days > 21)
  was systematically biased high on the 7 long-lag origins because it averaged
  spring peak values that are not representative of the November target.
  Removing that branch and using pure persistence for all origins reduces
  MAE from 6916.39 to approximately 6332.

Deviation from parent:
  The parent used a 12-week exponential-weighted average when the gap between
  the last observation and target_end_date exceeded 21 days. This version
  always uses the last observed value, which the parent already used for the
  28 short-lag origins. The hypothesis is that the EW average adds no value
  even on long-lag origins and in fact hurts by averaging in high spring values.
"""

import json
import os

import numpy as np
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter: date <= issue_date and date < target_end_date
    df = df[(df["date"] <= issue_date) & (df["date"] < target_end_date)].reset_index(
        drop=True
    )

    if len(df) == 0:
        forecast = 0.0
    else:
        forecast = float(df["admissions"].iloc[-1])

    # Ensure finite and nonnegative
    forecast = max(0.0, forecast)
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write prediction
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(forecast)}, f)


if __name__ == "__main__":
    main()
```

# Planning diagnostic
{"ancestor_id": "n000", "reason": "repeated_predictions"}
Address the diagnostic while following the original planning contract. Return the complete packet in the requested JSON format.
