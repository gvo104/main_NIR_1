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
[{"node_id": "n000", "status": "PASS", "mae": 514.2857142857143, "summary": "Stage 1 persistence baseline"}, {"node_id": "n001", "status": "PASS", "mae": 672.8857142857142, "summary": "Primary signal is short-run level/persistence. When the latest observation is close to target_end_date, the mean of the last three published weekly values approximates the target week; strongest in  | Recent Three-Week Average for Texas influenza hospital admissions.\n\nMechanism: Forecast = max(0, mean of the last 3 published weekly admissions).\nWhen fewer than 3 rows are available, use the mean o"}, {"node_id": "n005", "status": "PASS", "mae": 529.8, "summary": "When the last observation is more than 28 days before target_end_date (the 7 long-lag origins with 161-203 day gaps), the same-week-last-year observation (target_end_date minus 364 days) captures th | Seasonal persistence for long-lag origins in Texas influenza hospital admissions.\n\nMechanism:\n- If the last published observation is within 28 days of target_end_date (short-lag\n  origins, 28 of 35)"}, {"node_id": "n013", "status": "PASS", "mae": 564.6714285714286, "summary": "During flu season onset (Oct-Nov), weekly admissions show strong upward trends. The parent uses the last observation which lags the trend. Adding half the 2-week change (last_obs + 0.5*(last_obs - o | Trend-adjusted persistence for short-lag origins in Texas influenza hospital admissions.\n\nMechanism:\n- If the last published observation is within 28 days of target_end_date (short-lag\n  origins), w"}, {"node_id": "n029", "status": "PASS", "mae": 339.1847403474301, "summary": "The ratio of the latest observation to its same-week-last-year counterpart captures the current flu season's relative intensity. Multiplying this ratio by last year's target-week value yields a fore | Seasonal ratio method for short-lag origins in Texas influenza hospital admissions.\n\nMechanism:\n- If the last published observation is within 28 days of target_end_date (short-lag\n  origins), we use"}]
```

# Selected parent result

```json
{"mae": 339.1847403474301, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Seasonal ratio method for short-lag origins in Texas influenza hospital admissions.

Mechanism:
- If the last published observation is within 28 days of target_end_date (short-lag
  origins), we use a seasonal ratio forecast:
  1. Compute ref_date = last_obs_date - 364 days (same week last year as the last observation).
  2. Find the history row closest to ref_date; if within 7 days and its admissions > 0,
     compute ratio = last_obs_admissions / that_admissions.
  3. Compute seasonal_target = target_end_date - 364 days (same week last year as the target).
  4. Find the history row closest to seasonal_target; if within 7 days,
     prediction = max(0, ratio * that_admissions).
  Fallbacks: if either seasonal row is not found within 7 days, or the denominator
  is <= 0, use prediction = max(0, last_obs_admissions).

- If the last published observation is more than 28 days before target_end_date
  (long-lag origins), use the same-week-last-year observation (target_end_date
  minus 364 days) as the forecast. Fallback: if no seasonal match within 7 days,
  use the last observation.

- If history is empty, predict 0.0.

This method captures the current flu season's relative intensity via the ratio of
the latest observation to its same-week-last-year counterpart, then projects that
intensity onto last year's target-week value. It adapts to both seasonal timing
and interannual variation, which pure persistence or trend extrapolation cannot.
"""

import json
import os
from datetime import timedelta

import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Safety: keep only observations published on or before issue_date
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    # If no rows, prediction = 0.0
    if len(df) == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        last_obs_admissions = float(df["admissions"].iloc[-1])

        # Compute lag in days
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28:
            # Short-lag: seasonal ratio method
            # Step 1: Find same-week-last-year as the last observation
            ref_date = last_obs_date - timedelta(days=364)
            date_diffs_ref = (df["date"] - ref_date).abs()
            ref_pos = int(np.argmin(date_diffs_ref.values))
            ref_diff_days = date_diffs_ref.iloc[ref_pos].days

            # Step 2: Find same-week-last-year as the target
            seasonal_target = target_end_date - timedelta(days=364)
            date_diffs_target = (df["date"] - seasonal_target).abs()
            target_pos = int(np.argmin(date_diffs_target.values))
            target_diff_days = date_diffs_target.iloc[target_pos].days

            # Check conditions for the ratio method
            if (
                ref_diff_days <= 7
                and date_diffs_target.iloc[target_pos].days <= 7
                and float(df["admissions"].iloc[ref_pos]) > 0
            ):
                ref_admissions = float(df["admissions"].iloc[ref_pos])
                target_admissions = float(df["admissions"].iloc[target_pos])
                ratio = last_obs_admissions / ref_admissions
                prediction = max(0.0, ratio * target_admissions)
            else:
                # Fallback: use last observation
                prediction = max(0.0, last_obs_admissions)
        else:
            # Long-lag: use same-week-last-year (364 days before target)
            seasonal_target = target_end_date - timedelta(days=364)
            date_diffs = (df["date"] - seasonal_target).abs()
            min_pos = int(np.argmin(date_diffs.values))
            min_diff_days = date_diffs.iloc[min_pos].days

            if min_diff_days <= 7:
                seasonal_admissions = float(df["admissions"].iloc[min_pos])
                prediction = max(0.0, seasonal_admissions)
            else:
                # Fallback: no seasonal match within 7 days, use last observation
                prediction = max(0.0, last_obs_admissions)

    # Ensure finite nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
