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
[{"node_id": "n000", "status": "PASS", "mae": 6332.714285714285, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 6423.668027210884, "summary": "A linear trend fitted to the most recent up-to-8 observations captures the direction and rate of change. For short-lag origins during seasonal onset (w<=4 weeks), this extrapolates the rising trajec | Linear trend on recent 6-week window for weekly US influenza hospital admissions.\n\nMechanism:\n- Fit OLS linear trend to the last min(6, n) observations from history.csv.\n- Compute w = (target_end_da"}, {"node_id": "n009", "status": "PASS", "mae": 6730.153741496599, "summary": "A single-year annual analogue is sensitive to that year's flu severity. Averaging the same-ISO-week value across all available years in history provides a more robust seasonal estimate, reducing var | Multi-year same-week average for long-lag origins in weekly US influenza hospital admissions.\n\nMechanism:\n- Read history.csv and task.json.\n- Compute w = (target_end_date - last_obs_date).days / 7.0"}, {"node_id": "n020", "status": "PASS", "mae": 6235.571428571428, "summary": "When target_lag_days is 14, the latest released level is a lower-variance forecast than a six-week OLS trend. When target is 161-203 days ahead, the same ISO week from the most recent completed seas | Persistence for short lag and latest-season analogue for long lag.\n\nMechanism:\n- Read history.csv and task.json; sort by date.\n- Let n = len(df), last_date = df['date'].iloc[-1], last_val = df['admi"}, {"node_id": "n042", "status": "PASS", "mae": 5387.071282389412, "summary": "The ratio of the target week to the last-observed week in the previous season captures the seasonal shape (e.g., week 47 is typically 1.58x week 45 during flu onset). Scaling the current level by th | Seasonal ratio adjustment for short lag, latest-season analogue for long lag.\n\nMechanism:\n- Read history.csv and task.json; sort by date.\n- Let n = len(df), last_date = df['date'].iloc[-1], last_val"}]
```

# Selected parent result

```json
{"mae": 5387.071282389412, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
#!/usr/bin/env python3
"""
Seasonal ratio adjustment for short lag, latest-season analogue for long lag.

Mechanism:
- Read history.csv and task.json; sort by date.
- Let n = len(df), last_date = df['date'].iloc[-1], last_val = df['admissions'].iloc[-1].
- If n == 0: prediction = 0.
- If n == 1: prediction = last_val.
- Else compute w = (target_end_date - last_date).days / 7.0.
- If w <= 4 (short lag):
  1. Get ISO week number of last_obs_date and ISO week number of target_end_date.
  2. For the previous calendar year (last_obs_date.year - 1), compute the Saturday
     of each of those ISO weeks.
  3. Find the closest history row to each Saturday (within 7 days).
  4. If both found and denominator > 0: ratio = prev_year_target_week_val / prev_year_last_week_val
     prediction = last_val * ratio
  5. Fallback: if either previous-year value not found or denominator is zero, use persistence.
- If w > 4 (long lag): latest-season analogue (most recent year with matching ISO week).
- Clip to >= 0. Write finite JSON to ./working/prediction.json.

Deviation from parent:
- Short lag branch now uses seasonal ratio from the previous year instead of pure persistence.
  This exploits the seasonal shape (e.g., week 47 is typically ~1.58x week 45 during flu
  onset) to improve forecasts during seasonal transitions where the target week is at a
  different intensity than the last observed week.
"""

import json
import os
from datetime import datetime, timedelta
import numpy as np
import pandas as pd


def saturday_of_iso_week(year, week):
    """Return the Saturday (as datetime) of the given ISO week in the given calendar year."""
    jan4 = datetime(year, 1, 4)
    monday_w1 = jan4 - timedelta(days=jan4.weekday())
    monday_target = monday_w1 + timedelta(weeks=week - 1)
    saturday = monday_target + timedelta(days=5)
    return saturday


def find_closest_value(df, target_ts, max_days=7):
    """Find the admissions value closest to target_ts within max_days. Return None if not found."""
    diffs = (df["date"] - target_ts).abs()
    min_diff = diffs.min()
    if min_diff <= pd.Timedelta(days=max_days):
        idx = diffs.idxmin()
        return float(df["admissions"].iloc[idx])
    return None


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    elif n == 1:
        prediction = float(df["admissions"].iloc[0])
    else:
        last_obs_date = df["date"].iloc[-1]
        last_val = float(df["admissions"].iloc[-1])
        w = (target_end_date - last_obs_date).days / 7.0

        if w <= 4:
            # Short lag: seasonal ratio adjustment from previous year
            last_iso = last_obs_date.isocalendar()
            last_week = last_iso[1]  # ISO week number of last observed date

            target_iso = target_end_date.isocalendar()
            target_week = target_iso[1]  # ISO week number of target

            prev_year = int(last_obs_date.year) - 1

            # Compute the Saturday of each ISO week in the previous year
            sat_last_week = saturday_of_iso_week(prev_year, last_week)
            sat_target_week = saturday_of_iso_week(prev_year, target_week)

            prev_last_val = find_closest_value(df, pd.Timestamp(sat_last_week))
            prev_target_val = find_closest_value(df, pd.Timestamp(sat_target_week))

            if (
                prev_last_val is not None
                and prev_target_val is not None
                and prev_last_val > 0
            ):
                ratio = prev_target_val / prev_last_val
                prediction = last_val * ratio
            else:
                # Fallback: persistence when previous-year data unavailable
                prediction = last_val
        else:
            # Long lag: latest-season analogue
            target_iso = target_end_date.isocalendar()
            target_week = target_iso[1]  # ISO week number

            years = sorted(df["date"].dt.year.unique(), reverse=True)

            prediction = None
            for year in years:
                candidate = saturday_of_iso_week(int(year), target_week)
                candidate_ts = pd.Timestamp(candidate)

                diffs = (df["date"] - candidate_ts).abs()
                min_diff = diffs.min()

                if min_diff <= pd.Timedelta(days=7):
                    idx = diffs.idxmin()
                    prediction = float(df["admissions"].iloc[idx])
                    break

            if prediction is None:
                # Fallback: median of admissions in the same calendar month
                target_month = target_end_date.month
                same_month = df[df["date"].dt.month == target_month]
                if len(same_month) > 0:
                    prediction = float(same_month["admissions"].median())
                else:
                    prediction = float(df["admissions"].median())

        prediction = max(0.0, prediction)

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
