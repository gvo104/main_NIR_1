# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly California influenza hospital admissions.

The program is evaluated independently at 35 rolling forecast origins. At each origin it receives only:
- ./input/history.csv with columns date,admissions;
- ./input/task.json with issue_date, reference_date, and target_end_date.

It must write exactly one finite nonnegative numeric forecast to ./working/prediction.json as {"prediction": number}. The score is mean absolute error (MAE) over all origins; lower is better. A candidate receives no MAE unless all 35 origins succeed.

history.csv contains only observations published by issue_date. Dates are authoritative and the history can contain large seasonal gaps. The last row is not necessarily the week before target_end_date, and row offsets such as n-52 are not calendar-year lags unless dates prove that they are. Align every forecast to target_end_date from task.json and never use future observations.

The sandbox has no network or secrets. Available packages are the Python standard library, NumPy, pandas, scikit-learn, SciPy, statsmodels, XGBoost, and LightGBM. Keep execution deterministic and comfortably below 120 seconds for one origin.

# Released data overview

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

# Independent sample

sample_id: n049. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n023-d001", "hypothesis": "When the OLS slope is negative (declining flu season), linear extrapolation can undershoot the true floor; persistence (last observed value) is more reliable. When slope is positive, OLS captures the rising trend. Gating on slope sign avoids the worst-case undershoot during decline while preserving OLS's strength during rise. Expected to match or beat 482.90.", "implementation_instructions": "Read ./input/task.json for target_end_date and issue_date. Read ./input/history.csv, parse dates, sort ascending, filter to date <= issue_date. If empty, write 0. Compute gap = (target_end_date - latest_obs_date).days. If gap <= 14: take the last min(6, len(history)) rows. If fewer than 2 rows, forecast = last value. Otherwise, fit OLS with x = 0..n-1, y = admissions. If slope >= 0: forecast = intercept + slope*(n-1+h) where h = max(1, gap//7). If slope < 0: forecast = last_observed_value. Clamp to >= 0. If gap > 14: compute analogue_date = target_end_date - 364 days. Find the history row closest to analogue_date (tolerance 14 days); if found, use its value. Else, ISO-week match in analogue's ISO year (median). Else, median of Nov 1–Jan 31 in analogue's calendar year. Else, overall median. Fallback: if all admissions are 0, forecast = 0. Write {\"prediction\": forecast} to ./working/prediction.json.", "rationale": "n010 (OLS, 6 points) scored 482.90 MAE. During the declining phase (Mar–May), a linear fit through 6 points of a decelerating decline extrapolates below the actual admissions floor, inflating MAE. Switching to persistence when slope < 0 caps the downside error on those origins without affecting the rising-phase origins that dominate the 28 short-lag cases.", "title": "OLS 6-point with slope sign gate", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"], "expected": "Slope is positive (~23/week from 30→142), so OLS branch is taken and forecast > 142 (last observed)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 515.3879485357143. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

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

# Response format

Write one complete runnable forecasting program for the assigned direction. The task contract defines the inputs, output and resource limits.

1. Implement the assigned mechanism and use calendar dates throughout. For an initial model, implement the forecast directly from the task inputs. If a parent program is supplied, reuse the parts that fit the direction. For a repair, fix the failing operation and preserve the intended forecast on valid inputs.
2. Trace the supplied control input through the actual code, from input parsing to prediction. Verify the dates, horizon, branch and expected result, including types and units. Check one relevant boundary such as a missing observation or a zero denominator. Use the control data only for this check. Read every observation from the program's input at runtime. If the plan's example and its formula disagree, implement the intended mechanism within the task contract and explain the correction briefly in the module docstring.
3. Use a fallback only for a stated condition. Make sure a valid input reaches the main mechanism. Let unexpected implementation errors surface. For learned methods, align training features with the information and horizon available at forecast time.
4. Include all imports and the program entry point. Keep the module docstring focused on the mechanism, applicability and any material deviation. End the answer after the closing fence.

Return exactly one fenced Python code block and no surrounding prose.
