# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly US influenza hospital admissions.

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
- 2022-10-01,891
- 2022-10-08,1276
- 2022-10-15,1618
- 2024-04-13,3957
- 2024-04-20,2860
- 2024-04-27,2337

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n019. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n008-d001", "hypothesis": "The ratio of the last observation to its same-calendar-week historical mean captures the year-specific intensity multiplier. Applying this ratio to the target week's seasonal expected value projects forward while respecting the seasonal shape. This multiplicative mechanism differs from additive linear trend and uses the seasonal information the parent discards in the short-lag branch.", "implementation_instructions": "In the short-lag branch (target_lag_days <= 21): 1) Compute seasonal_mean_last: for k=1,2,..., anchor=last_obs_date-364*k days; collect admissions within 4 days of each anchor; average them. 2) Compute seasonal_mean_target: same procedure anchored at target_end_date. 3) If seasonal_mean_last > 0 and seasonal_mean_target > 0: ratio = last_obs / seasonal_mean_last; forecast = ratio * seasonal_mean_target. 4) Fallback: if seasonal_mean_last has 0 matches or equals 0, use last_obs. If seasonal_mean_target has 0 matches, use last_obs. 5) Clip to max(0, forecast). Long-lag branch unchanged. Required inputs: history.csv, task.json. No new dependencies.", "rationale": "The parent ignores all calendar information in the short-lag branch, yet the calendar rows for the short_lag case show 2023-11-25=4387 versus the last observation 2024-11-09=2516, revealing strong seasonal structure (the target week is at a higher seasonal point) that a linear trend cannot capture.", "title": "Seasonal ratio scaling for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "Forecast exceeds 2516 because the target-week seasonal mean (4387 from 2023-11-25) exceeds the last-observation-week seasonal mean (2776 from 2023-11-11); expected value approximately 2516/2776*4387 ≈ 3975."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6730.1537414966. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Linear trend extrapolation with lag-based switching.

Mechanism:
  1. Compute target_lag_days = (target_end_date - last_obs_date).days.
  2. Short-lag branch (target_lag_days <= 21):
     - Take the last min(6, len(df)) observations.
     - Assign x = week offset from last observation (0, -1, -2, ...).
     - Fit y = a + b*x via numpy.polyfit(x, y, 1).
     - Extrapolate to x = target_lag_days / 7.0.
     - Clip forecast to max(0, predicted).
     - Fallback: if fewer than 3 observations, use the last observation value.
  3. Long-lag branch (target_lag_days > 21):
     - Use the parent's seasonal mean algorithm: anchor at target_end_date - 364*k,
       collect matches within 4 days, average them.
     - Fallback: 1 match use it; 0 matches use median of history.
  4. Ensure forecast is finite and nonnegative.

Applicability:
  For short-lag origins (28/35), the recent level and trend are far more
  informative than a same-calendar-week value from 52+ weeks prior. The linear
  trend captures seasonal acceleration/deceleration in the current season.
  For long-lag origins, recent observations are too stale to extrapolate from,
  so the seasonal mean is retained as a robust fallback.
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        forecast = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_obs_date).days

        if target_lag_days <= 21:
            # Short-lag branch: linear trend extrapolation
            n_points = min(6, len(df))
            recent = df.iloc[-n_points:].reset_index(drop=True)

            if len(recent) < 3:
                # Fallback: use last observation
                forecast = float(recent["admissions"].iloc[-1])
            else:
                # Assign x = week offset from last observation (0, -1, -2, ...)
                x = np.arange(
                    n_points - 1, -1, -1, dtype=float
                )  # [n-1, n-2, ..., 1, 0]
                # Wait: x should be [0, -1, -2, ...] for last, second-to-last, etc.
                # Last observation has x=0, one before has x=-1, etc.
                x = -np.arange(n_points - 1, -1, -1, dtype=float)  # [0, -1, -2, ...]
                # Actually let's be explicit:
                # Index 0 in recent = oldest of the recent, index n-1 = newest
                # x for index i = (i - (n-1)) = i - n + 1
                # So x = [-n+1, -n+2, ..., -1, 0]
                x = np.arange(n_points) - (
                    n_points - 1
                )  # [-5, -4, -3, -2, -1, 0] for n=6

                y = recent["admissions"].values.astype(float)

                # Fit linear: y = a + b*x
                coeffs = np.polyfit(x, y, 1)  # returns [b, a]
                b, a = coeffs[0], coeffs[1]

                # Extrapolate to x = target_lag_days / 7.0
                x_future = target_lag_days / 7.0
                predicted = a + b * x_future

                forecast = max(0.0, float(predicted))
        else:
            # Long-lag branch: multi-year seasonal mean (parent algorithm)
            first_date = df["date"].iloc[0]

            matches = []
            k = 1
            while True:
                anchor = target_end_date - timedelta(days=364 * k)
                anchor_ts = pd.Timestamp(anchor)

                # Stop when anchor is before the first available observation
                if anchor_ts < first_date:
                    break

                # Find the observation closest to the anchor
                diffs = (df["date"] - anchor_ts).abs()
                closest_idx = diffs.idxmin()
                diff_days = diffs.iloc[closest_idx].days

                if diff_days <= 4:
                    matches.append(float(df["admissions"].iloc[closest_idx]))

                k += 1

            # Determine forecast based on number of matches
            if len(matches) >= 2:
                forecast = float(np.mean(matches))
            elif len(matches) == 1:
                forecast = float(matches[0])
            else:
                forecast = float(df["admissions"].median())

    # Ensure finite and nonnegative
    forecast = max(0.0, forecast)
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write prediction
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
