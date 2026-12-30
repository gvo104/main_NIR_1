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

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Texas influenza hospital admissions.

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
- 2022-10-01,129
- 2022-10-08,225
- 2022-10-15,311
- 2024-04-13,208
- 2024-04-20,190
- 2024-04-27,150

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 339}, {"date": "2024-03-30", "admissions": 301}, {"date": "2024-04-06", "admissions": 247}, {"date": "2024-04-13", "admissions": 208}, {"date": "2024-04-20", "admissions": 190}, {"date": "2024-04-27", "admissions": 150}], "calendar_rows": [{"date": "2023-11-18", "admissions": 373}, {"date": "2023-04-29", "admissions": 110}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 514.2857142857143, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 470.77142857142854, "summary": "Primary signal is annual seasonality. When target_end_date has a published value exactly 52 weeks earlier, that value estimates the target, especially in long_lag where current-season data are missi | 52-Week Calendar Analogue for weekly Texas influenza hospital admissions.\n\nMechanism: The primary signal is annual seasonality. Compute d0 = target_end_date - 364 days.\nIf a history row exists at ex"}, {"node_id": "n007", "status": "PASS", "mae": 739.0285714285715, "summary": "Averaging the 52-week analogue with the 104-week analogue (when available) reduces the variance of the seasonal estimate by smoothing over year-to-year intensity fluctuations. This should help on lo | Multi-Season Analogue Average for weekly Texas influenza hospital admissions.\n\nMechanism: The primary signal is annual seasonality. We compute two analogue dates:\n- d0 = target_end_date - 364 days ("}, {"node_id": "n017", "status": "PASS", "mae": 489.3085714285714, "summary": "Averaging all history rows within a ±14-day window around the 52-week analogue date reduces single-week noise in the seasonal estimate. Flu admissions can spike or dip in any given week due to repor | Seasonal Window Mean around 52-Week Analogue for weekly Texas influenza hospital admissions.\n\nMechanism: The primary signal is annual seasonality. Instead of averaging across\ndifferent flu seasons ("}, {"node_id": "n037", "status": "PASS", "mae": 361.9120130747028, "summary": "Scaling the 52-week analogue by the ratio of the most recent observation to its own 52-week analogue captures year-to-year intensity changes. When the current season is running stronger (or weaker)  | Ratio-Scaled 52-Week Analogue for weekly Texas influenza hospital admissions.\n\nMechanism: The primary signal is the 52-week seasonal analogue (last year's value\nat the same point in the season). To "}]
```

# Selected parent result

```json
{"mae": 361.9120130747028, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
#!/usr/bin/env python3
"""
Ratio-Scaled 52-Week Analogue for weekly Texas influenza hospital admissions.

Mechanism: The primary signal is the 52-week seasonal analogue (last year's value
at the same point in the season). To account for year-to-year intensity changes,
we scale the analogue by the ratio of the most recent observation to its own
52-week analogue. When the current season is running stronger (or weaker) than
last year at a comparable point, the forecast is adjusted proportionally.

Steps:
1. Read task.json and history.csv; filter to dates <= issue_date.
2. Compute d0 = target_end_date - 364 days. Find A: the admissions value at d0
   (exact match), or nearest within ±7 days. If neither found, fall back to mean
   of last min(4, len(df)) values.
3. Iterate observations from most recent to oldest. For each observation (date r,
   value R): compute r_analogue = r - 364 days. If a row exists at r_analogue
   (exact or within ±7 days) with value R_a > 0, set ratio = R / R_a and break.
4. If a valid ratio is found, prediction = ratio * A.
5. If no valid ratio found, prediction = A.
6. If df is empty, prediction = 0.
7. Clamp: if not finite or negative, set to 0.
8. Write to ./working/prediction.json.

Applicability: Best when the history contains observations from both the current
season and the prior season at comparable points. The ratio captures the relative
intensity of the current season versus last year, providing a data-driven scaling
factor that adapts to year-to-year flu season variation.

Material deviation: For the analogue lookup in step 3, a ±7-day tolerance is used
(in addition to exact match) to handle potential gaps in the data, consistent with
the tolerance used in step 2 for finding A.
"""

import json
import math
import os
from datetime import datetime, timedelta

import pandas as pd


def find_value_at_date(df, target_date, tol_days=7):
    """Find the admissions value at target_date (exact or within tol_days)."""
    # Try exact match first
    mask_exact = df["date"] == target_date
    if mask_exact.any():
        return float(df.loc[mask_exact, "admissions"].iloc[0])

    # Try within tolerance
    date_diff = (df["date"] - target_date).dt.days.abs()
    mask_tol = date_diff <= tol_days
    if mask_tol.any():
        # Find the closest one
        closest_idx = date_diff[mask_tol].idxmin()
        return float(df.loc[closest_idx, "admissions"])

    return None


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")
    issue_date = datetime.strptime(task["issue_date"], "%Y-%m-%d")

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Defensive filter: only use rows on or before issue_date
    df = df[df["date"] <= pd.Timestamp(issue_date)].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        # Step 2: Compute d0 and find A (the 52-week analogue value)
        d0 = pd.Timestamp(target_end_date - timedelta(days=364))
        A = find_value_at_date(df, d0, tol_days=7)

        if A is None:
            # Fallback: mean of last min(4, len(df)) values
            last_n = min(4, len(df))
            A = float(df["admissions"].tail(last_n).mean())

        # Steps 3-5: Find ratio from most recent observation with valid analogue
        ratio = None
        # Iterate from most recent to oldest
        for i in range(len(df) - 1, -1, -1):
            r_date = df.loc[i, "date"]
            R = float(df.loc[i, "admissions"])
            r_analogue = r_date - pd.Timedelta(days=364)
            R_a = find_value_at_date(df, r_analogue, tol_days=7)
            if R_a is not None and R_a > 0:
                ratio = R / R_a
                break

        if ratio is not None:
            prediction = ratio * A
        else:
            prediction = A

    # Step 7: Clamp to finite nonnegative
    if not math.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Step 8: Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```

# Planning diagnostic
{"message": "planner must return exactly 2 directions", "reason": "response_format"}
Address the diagnostic while following the original planning contract. Return the complete packet in the requested JSON format.
