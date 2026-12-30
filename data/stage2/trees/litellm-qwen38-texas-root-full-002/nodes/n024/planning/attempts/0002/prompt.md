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
[{"node_id": "n000", "status": "PASS", "mae": 514.2857142857143, "summary": "Stage 1 persistence baseline"}, {"node_id": "n001", "status": "PASS", "mae": 685.6, "summary": "When target_end is within 28 days of the latest observation, admissions are near the current local level; mean of last 3 weeks tracks recent surge or decline. | Recent 3-week level (persistence) for weekly Texas influenza hospital admissions.\n\nMechanism:\n- If the target end date is within 28 days of the latest observation,\n  forecast the mean of the last 3 "}, {"node_id": "n004", "status": "PASS", "mae": 529.8, "summary": "Using the most recent observed value instead of the 3-week mean captures the current level more accurately, especially during trends (surges or declines). Expected to reduce MAE on the 28 short-lag  | Last-value persistence for short lag, prior-year seasonal for long lag.\n\nMechanism:\n- If the target end date is within 28 days of the latest observation,\n  forecast the most recent observed admissio"}, {"node_id": "n011", "status": "PASS", "mae": 529.8, "summary": "Expanding the prior-year search window from 7 to 14 days will find valid seasonal matches for long-lag origins where the exact prior-year week is missing from the released history, and replacing the | Wider seasonal window with persistence fallback for long lag.\n\nMechanism:\n- If the target end date is within 28 days of the latest observation,\n  forecast the most recent observed admission value (p"}, {"node_id": "n024", "status": "PASS", "mae": 486.0857142857143, "summary": "For origins within 28 days of the latest observation, the parent's last value preserves current level but discards recent momentum. Adding a damped 4-week slope should reduce MAE when admissions are | Damped 4-week trend for short lag with seasonal anchor for long lag.\n\nMechanism:\n- If the target end date is within 28 days of the latest observation (short lag):\n  1. Find the row closest to (last."}]
```

# Selected parent result

```json
{"mae": 486.0857142857143, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
#!/usr/bin/env python3
"""
Damped 4-week trend for short lag with seasonal anchor for long lag.

Mechanism:
- If the target end date is within 28 days of the latest observation (short lag):
  1. Find the row closest to (last.date - 28 days), accepting only if within 14 days.
  2. If found, compute slope = (last.admissions - old.admissions) / ((last.date - old.date).days / 7).
     If the denominator is zero (same date), set slope = 0.
  3. prediction = last.admissions + 0.5 * slope (damped trend).
  4. If no suitable old row exists, fall back to persistence (last.admissions).
- If the gap exceeds 28 days (long lag):
  1. Compute anchor = target_end_date - 365 days.
  2. Find the nearest row within 14 days of anchor (tie-break: earlier date).
  3. If found, prediction = that row's admissions.
  4. Fallback: persistence (last.admissions).
- Output is clipped to nonnegative.

Deviation from parent:
- The short-lag branch now adds a damped 4-week slope instead of pure persistence.
  This captures recent momentum when admissions are clearly rising or falling,
  while producing nearly the same forecast when the trend is flat.
"""

import json
import os
from datetime import datetime, timedelta

import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter to rows with date <= target_end_date (no future observations)
    df = df[df["date"] <= target_end_date].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_admissions = df["admissions"].iloc[-1]
        target_lag_days = (target_end_date - last_date).days

        if target_lag_days <= 28:
            # Short lag: damped 4-week trend
            target_old_date = last_date - timedelta(days=28)
            distances = (df["date"] - target_old_date).abs()
            min_dist = distances.min()

            if min_dist <= timedelta(days=14):
                # Find all rows at minimum distance, tie by earlier date
                candidates = df[distances == min_dist]
                old_row = candidates.sort_values("date").iloc[0]
                old_date = old_row["date"]
                old_admissions = old_row["admissions"]

                delta_days = (last_date - old_date).days
                if delta_days == 0:
                    slope = 0.0
                else:
                    slope = (last_admissions - old_admissions) / (delta_days / 7.0)

                prediction = last_admissions + 0.5 * slope
            else:
                # No suitable old row, fall back to persistence
                prediction = last_admissions
        else:
            # Long lag: seasonal anchor
            anchor_date = target_end_date - timedelta(days=365)
            distances = (df["date"] - anchor_date).abs()
            min_dist = distances.min()

            if min_dist <= timedelta(days=14):
                candidates = df[distances == min_dist]
                candidate = candidates.sort_values("date").iloc[0]
                prediction = candidate["admissions"]
            else:
                prediction = last_admissions

    # Clip to nonnegative
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
