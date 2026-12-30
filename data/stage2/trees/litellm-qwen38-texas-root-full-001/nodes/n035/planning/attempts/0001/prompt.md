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
[{"node_id": "n000", "status": "PASS", "mae": 514.2857142857143, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 470.77142857142854, "summary": "Primary signal is annual seasonality. When target_end_date has a published value exactly 52 weeks earlier, that value estimates the target, especially in long_lag where current-season data are missi | 52-Week Calendar Analogue for weekly Texas influenza hospital admissions.\n\nMechanism: The primary signal is annual seasonality. Compute d0 = target_end_date - 364 days.\nIf a history row exists at ex"}, {"node_id": "n007", "status": "PASS", "mae": 739.0285714285715, "summary": "Averaging the 52-week analogue with the 104-week analogue (when available) reduces the variance of the seasonal estimate by smoothing over year-to-year intensity fluctuations. This should help on lo | Multi-Season Analogue Average for weekly Texas influenza hospital admissions.\n\nMechanism: The primary signal is annual seasonality. We compute two analogue dates:\n- d0 = target_end_date - 364 days ("}, {"node_id": "n016", "status": "PASS", "mae": 470.77142857142854, "summary": "The single 52-week seasonal analogue with a 14-day matching tolerance is the dominant predictor for this series. The parent's regression from 470.77 to 739.03 came from tightening tolerance to 7 day | 52-Week Analogue with 14-Day Tolerance for weekly Texas influenza hospital admissions.\n\nMechanism: The dominant predictor is the single 52-week seasonal analogue.\nWe compute d0 = target_end_date - 3"}, {"node_id": "n035", "status": "PASS", "mae": 634.1809523809525, "summary": "For 14-day targets, the recent weeks' slope contains information about within-season acceleration or decline that a fixed prior-year analogue discards. Extrapolating the last 3 weeks should reduce e | Short-lag 3-week linear trend for weekly Texas influenza hospital admissions.\n\nMechanism: When the gap between the last observation and the target date is\nsmall (0 to 21 days), we fit a linear trend"}]
```

# Selected parent result

```json
{"mae": 634.1809523809525, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
#!/usr/bin/env python3
"""
Short-lag 3-week linear trend for weekly Texas influenza hospital admissions.

Mechanism: When the gap between the last observation and the target date is
small (0 to 21 days), we fit a linear trend through the last 3 (or fewer)
observations and extrapolate to the target date. This captures within-season
acceleration or decline that a fixed prior-year analogue would discard.

If the gap exceeds 21 days (or is negative), we fall back to the 52-week
seasonal analogue: find the history row closest to target_end_date - 364 days
within 14 days. If no such row exists, use the mean of the last 4 observations.

Applicability: The trend branch is most useful during active flu seasons when
admissions are changing rapidly week-over-week. The analogue branch handles
longer lags where the last observation is too stale for a meaningful trend.

Material deviation: None. Implements the planner instructions exactly.
"""

import json
import math
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def find_analogue_value(df, target_date, tolerance_days=14):
    """Find the admissions value at target_date or nearest within tolerance_days."""
    exact = df[df["date"] == target_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"])

    date_diff = (df["date"] - target_date).dt.days.abs()
    mask = date_diff <= tolerance_days
    if mask.any():
        min_diff = date_diff[mask].min()
        closest = df.loc[date_diff[mask] == min_diff]
        return float(closest.iloc[0]["admissions"])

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
        d_last = df["date"].iloc[-1]
        gap_days = (target_end_date - d_last.to_pydatetime()).days

        if 0 <= gap_days <= 21:
            # Trend branch: last 3 rows or fewer
            n = min(3, len(df))
            recent = df.tail(n).reset_index(drop=True)

            if n == 1:
                prediction = float(recent["admissions"].iloc[0])
            else:
                # Fit y = alpha + beta * ((date - first_date).days / 7)
                first_date = recent["date"].iloc[0]
                x = ((recent["date"] - first_date).dt.days / 7.0).values.astype(float)
                y = recent["admissions"].values.astype(float)

                x_mean = x.mean()
                y_mean = y.mean()
                sxx = float(np.sum((x - x_mean) ** 2))

                if sxx == 0.0 or not math.isfinite(sxx):
                    prediction = float(recent["admissions"].iloc[-1])
                else:
                    sxy = float(np.sum((x - x_mean) * (y - y_mean)))
                    beta = sxy / sxx
                    alpha = y_mean - beta * x_mean

                    x_target = (target_end_date - first_date.to_pydatetime()).days / 7.0
                    prediction = alpha + beta * x_target

                    if not math.isfinite(prediction):
                        prediction = float(recent["admissions"].iloc[-1])

            # Replace negative values by 0
            if prediction < 0:
                prediction = 0.0
        else:
            # Analogue branch: 52-week seasonal analogue
            d0 = pd.Timestamp(target_end_date - timedelta(days=364))
            v1 = find_analogue_value(df, d0, tolerance_days=14)

            if v1 is not None:
                prediction = v1
            else:
                last_n = min(4, len(df))
                prediction = float(df["admissions"].tail(last_n).mean())

    # Ensure prediction is finite and nonnegative
    if not math.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```
