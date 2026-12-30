# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Illinois influenza hospital admissions.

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
- 2022-10-01,10
- 2022-10-08,12
- 2022-10-15,28
- 2024-04-13,186
- 2024-04-20,122
- 2024-04-27,86

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n013. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n005-d001", "hypothesis": "During epidemic growth or decline, a linear trend fitted to the last 6 observations and extrapolated one week to target_end_date outperforms both persistence and mean-of-4 by capturing the direction and rate of change. Expected benefit on short-lag origins where the series is in a clear trend phase (e.g., accelerating growth in early flu season).", "implementation_instructions": "Read task.json and history.csv as before. Compute target_lag_days. If target_lag_days <= 14: take the last min(6, n_rows) observations. If n_rows >= 3, fit OLS linear regression (x = 0..n-1, y = admissions). Extrapolate to x = n (one step beyond last observation). prediction = max(0, intercept + slope * n). If n_rows < 3, fall back to the last observed value. If target_lag_days > 14: use seasonal_analogue (same logic as parent: closest obs to target_end_date-365 within ±14 days, else mean of 3 nearest, else same-month median for n<53). Fallback: if all admissions are zero, prediction = 0.0.", "rationale": "In the short_lag case, the last 6 values (2,1,5,12,27,34) show clear accelerating growth. A linear fit gives slope≈7.0/week, extrapolating to 38 at the target week—higher than persistence (34) and much higher than mean-of-4 (19.5). The seasonal analogue (≈102 from 2023-11-25) is too high for the current trajectory, so a trend-based short-term forecast sits between persistence and the seasonal value, likely closer to truth during the ramp-up phase.", "title": "Linear trend extrapolation for short lags", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "prediction is approximately 38 (linear extrapolation of last 6 values 2,1,5,12,27,34 with slope≈7 gives intercept≈-4, value at x=6 is 38), which is strictly greater than the last observed value of 34"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 404.95599999999996. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Lag-decay blend: weighted interpolation between recent level and seasonal analogue.

Mechanism:
  - Compute target_lag_days from last observation date to target_end_date.
  - Compute recent_level = mean of the last min(4, n_rows) admissions values.
  - Compute seasonal_analogue: target_end_date - 365 days, find closest observation
    within ±14 days (use its value), else mean of 3 nearest.
    If n_rows < 53, use median of same-calendar-month ±1 observations.
  - Compute weight w = clip(1.0 - (target_lag_days - 14) / 150.0, 0.0, 1.0).
    At lag=14, w=1.0 (pure recent). At lag=164, w=0.0 (pure seasonal).
  - prediction = w * recent_level + (1 - w) * seasonal_analogue.

Applicability:
  - For short lags (≤14 days), the recent level dominates, capturing current epidemic state.
  - For long lags (≥164 days), the seasonal analogue dominates, leveraging annual periodicity.
  - For intermediate lags, a smooth linear blend provides robustness at boundaries.

Deviation note:
  - None from the planner instructions. Implementation follows the specified formula exactly.
  - Uses 365-day offset for the seasonal analogue; the ±14-day search window absorbs
    the 1-day difference from an exact 52-week (364-day) offset.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    if n_rows == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_obs_date).days

        # Compute recent level: mean of last min(4, n_rows) observations
        n_recent = min(4, n_rows)
        recent_level = float(df["admissions"].iloc[-n_recent:].mean())

        # Compute seasonal analogue
        if n_rows < 53:
            # Fallback for short history: median of same calendar month ±1
            target_month = target_end_date.month
            months_in_range = {
                ((target_month - 1) % 12) + 1,
                target_month,
                ((target_month + 1) % 12) + 1,
            }
            mask = df["date"].dt.month.isin(months_in_range)
            if mask.sum() > 0:
                seasonal_analogue = float(df.loc[mask, "admissions"].median())
            else:
                seasonal_analogue = float(df["admissions"].median())
        else:
            # Main mechanism: find observation closest to target_end_date - 365 days
            target_minus_1yr = target_end_date - pd.Timedelta(days=365)
            date_diffs = (df["date"] - target_minus_1yr).abs()
            closest_idx = date_diffs.idxmin()
            closest_diff = date_diffs[closest_idx]

            if closest_diff <= pd.Timedelta(days=14):
                seasonal_analogue = float(df.loc[closest_idx, "admissions"])
            else:
                # No observation within ±14 days: mean of 3 nearest
                n_nearest = min(3, n_rows)
                nearest_indices = date_diffs.nsmallest(n_nearest).index
                seasonal_analogue = float(df.loc[nearest_indices, "admissions"].mean())

        # Compute blend weight: decays linearly from 1.0 at lag=14 to 0.0 at lag=164
        w = float(np.clip(1.0 - (target_lag_days - 14) / 150.0, 0.0, 1.0))

        # Blend recent level and seasonal analogue
        prediction = w * recent_level + (1.0 - w) * seasonal_analogue

    # Ensure finite and nonnegative
    if not np.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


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
