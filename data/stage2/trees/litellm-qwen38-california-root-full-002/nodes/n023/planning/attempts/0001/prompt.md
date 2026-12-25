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

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly California influenza hospital admissions.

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
- 2022-10-01,68
- 2022-10-08,92
- 2022-10-15,87
- 2024-04-13,178
- 2024-04-20,154
- 2024-04-27,151

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 525.7714285714286, "summary": "Stage 1 persistence baseline"}, {"node_id": "n001", "status": "PASS", "mae": 896.8571428571429, "summary": "The value from the same week last year (target_end_date minus 364 days) captures seasonal peak magnitude. Most accurate when target falls in flu season (Nov-Feb) and the current season resembles the | Annual Analogue (52-week prior) forecasting for weekly California influenza hospital admissions.\n\nMechanism: The value from the same week last year (target_end_date minus 364 days)\ncaptures seasonal"}, {"node_id": "n004", "status": "PASS", "mae": 516.0285714285715, "summary": "When the latest released observation is within 14 days of target_end_date, the last released week is a direct estimate of current level; using it for the 28 short-lag origins should reduce MAE relat | Lag-aware persistence with 52-week seasonal fallback for weekly California influenza\nhospital admissions.\n\nMechanism:\n- If the latest released observation is within 14 days of target_end_date, use i"}, {"node_id": "n010", "status": "PASS", "mae": 482.8963265306121, "summary": "When recent observations exhibit a consistent upward or downward trend (as seen in the short_lag case: 30→30→70→130→89→142 over 6 weeks), a least-squares linear trend extrapolated to the target date | Linear trend extrapolation for short-lag origins with 52-week seasonal fallback\nfor weekly California influenza hospital admissions.\n\nMechanism:\n- If the latest released observation is within 14 day"}, {"node_id": "n023", "status": "PASS", "mae": 515.3879485357143, "summary": "Holt's double exponential smoothing (α=0.5, β=0.3) produces a more responsive and naturally damped forecast than OLS on 6 points, adapting to recent acceleration while avoiding overshoot. It capture | Holt's double exponential smoothing for short-lag origins with 52-week seasonal\nanalogue fallback for weekly California influenza hospital admissions.\n\nMechanism:\n- If the latest released observatio"}]
```

# Selected parent result

```json
{"mae": 515.3879485357143, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""
Holt's double exponential smoothing for short-lag origins with 52-week seasonal
analogue fallback for weekly California influenza hospital admissions.

Mechanism:
- If the latest released observation is within 14 days of target_end_date (gap <= 14):
  - Take the last min(6, len(history)) rows.
  - If fewer than 2 rows, use the last value (persistence fallback).
  - Apply Holt's double exponential smoothing with fixed alpha=0.5, beta=0.3.
  - Initialize: L = y[0], T = 0.
  - For t=1..n-1: L_new = alpha*y[t] + alpha*(L+T); T = beta*(L_new - L) + (1-beta)*T.
  - h = gap // 7 (weeks ahead).
  - forecast = L + h * T. Clamp to >= 0.
- If gap > 14: use the 52-week seasonal analogue logic (unchanged from parent).

This improves upon the parent's OLS linear trend extrapolation for short-lag origins
by adaptively tracking level and trend separately with exponential weighting.
Holt's method naturally damps the trend projection, which reduces overshoot on
non-monotonic recent patterns (e.g., dips before spikes in flu season onset).
All parameters are fixed, making execution fully deterministic and fast.
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def holt_forecast(y, alpha, beta, h):
    """Apply Holt's double exponential smoothing and forecast h periods ahead."""
    n = len(y)
    L = float(y[0])
    T = 0.0
    for t in range(1, n):
        L_old = L
        L = alpha * float(y[t]) + alpha * (L_old + T)
        T = beta * (L - L_old) + (1.0 - beta) * T
    return L + h * T


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")
    issue_date = datetime.strptime(task["issue_date"], "%Y-%m-%d")

    # Read history
    history = pd.read_csv("./input/history.csv")
    history["date"] = pd.to_datetime(history["date"])
    history = history.sort_values("date").reset_index(drop=True)

    # Keep only rows on or before issue_date (safety filter)
    history = history[history["date"] <= pd.Timestamp(issue_date)].reset_index(
        drop=True
    )

    # If history is empty, write zero and exit
    if len(history) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0}, f)
        return

    # Compute gap between latest observation and target
    latest_date = history["date"].iloc[-1]
    gap = (target_end_date - latest_date.to_pydatetime()).days

    if gap <= 14:
        # Holt's exponential smoothing branch
        n_recent = min(6, len(history))
        recent = history.tail(n_recent).reset_index(drop=True)

        if n_recent < 2:
            # Persistence fallback: not enough data for Holt's
            forecast = float(recent["admissions"].iloc[-1])
        else:
            y = recent["admissions"].values.astype(float)

            # Check for NaN/Inf
            if not np.all(np.isfinite(y)):
                forecast = 0.0
            else:
                alpha = 0.5
                beta = 0.3
                h = max(1, gap // 7)
                forecast = holt_forecast(y, alpha, beta, h)
    else:
        # Seasonal analogue branch (parent logic unchanged)
        analogue_date = target_end_date - timedelta(days=364)
        analogue_ts = pd.Timestamp(analogue_date)

        # Find the row closest to the analogue date
        history["dist_days"] = (history["date"] - analogue_ts).abs().dt.days

        min_dist_idx = history["dist_days"].idxmin()
        min_dist = int(history.loc[min_dist_idx, "dist_days"])

        if min_dist <= 14:
            # Primary mechanism: direct 52-week analogue (tolerance up to 14 days)
            forecast = float(history.loc[min_dist_idx, "admissions"])
        else:
            # Fallback 1: ISO week match in the analogue's ISO year
            iso_year, iso_week, _ = analogue_date.isocalendar()
            iso_cal = history["date"].dt.isocalendar()
            mask = (iso_cal["year"] == iso_year) & (iso_cal["week"] == iso_week)
            candidates = history.loc[mask, "admissions"]

            if len(candidates) > 0:
                forecast = float(candidates.median())
            else:
                # Fallback 2: median of Nov 1 – Jan 31 in the analogue's calendar year
                year = analogue_date.year
                nov_start = pd.Timestamp(year=year, month=11, day=1)
                jan_end = pd.Timestamp(year=year + 1, month=1, day=31)
                mask2 = (history["date"] >= nov_start) & (history["date"] <= jan_end)
                candidates2 = history.loc[mask2, "admissions"]

                if len(candidates2) > 0:
                    forecast = float(candidates2.median())
                else:
                    # Fallback 3: overall median
                    forecast = float(history["admissions"].median())

    # Ensure nonnegative and finite
    if not np.isfinite(forecast):
        forecast = 0.0
    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```
