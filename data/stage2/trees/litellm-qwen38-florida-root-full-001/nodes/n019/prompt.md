# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Florida influenza hospital admissions.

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
- 2022-10-01,78
- 2022-10-08,113
- 2022-10-15,101
- 2024-04-13,328
- 2024-04-20,243
- 2024-04-27,266

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n019. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n008-d001", "hypothesis": "For short-lag origins, the recent trend (direction and speed of change) contains predictive information that level-only persistence discards. When admissions are accelerating, a linear trend extrapolated to the target date outperforms the raw last observation. Expected effect: better forecasts during seasonal ramp-up or ramp-down phases where momentum is strong.", "implementation_instructions": "1. Read history.csv and task.json as in parent. 2. Compute lag_days. 3. For short-lag (lag_days <= 28): take last n = min(6, len(df)) observations. Fit OLS linear regression (x = 0..n-1, y = admissions). Compute R². If n < 3, fall back to parent (alpha=0.8, last_obs_val). If R² < 0.3 or slope < 0, fall back to parent. Else: x_target = (n-1) + lag_days/7.0; trend_forecast = intercept + slope * x_target. Blend: forecast = 0.5 * trend_forecast + 0.5 * seasonal_analogue_val. 4. For long-lag: use parent's approach (alpha=0.2, last_obs_val). 5. Find seasonal_analogue as in parent (closest to target-364, gap ≤ 21). If seasonal_analogue is None: use trend_forecast alone (or last_obs_val in fallback). 6. Clip to [0, inf). Write to ./working/prediction.json.", "rationale": "In the short_lag case, the last 4 observations (135, 113, 101, 347) show a sharp acceleration in the final week. The parent uses only the level (347), discarding the upward momentum. A linear trend (slope ≈ 62/week, R² ≈ 0.48) extrapolated 2 weeks forward gives ≈392, and a 50/50 blend with the seasonal analogue (701) gives ≈547, better capturing the seasonal ramp than the parent's 417.8.", "title": "Trend-extrapolated persistence component", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-19", "2024-11-02", "2024-11-09"], "expected": "Positive slope (≈62/week) and R² ≈ 0.48 > 0.3; trend extrapolation ≈392 at target; 50/50 blend with seasonal 701 gives ≈547"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 373.8114285714286. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Lag-aware blend of persistence and seasonal analogue for weekly Florida influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json.
  2. Compute last_obs (last row) and target_end_date.
  3. Find seasonal_analogue = row closest to (target_end_date - 364 days).
     If the gap exceeds 21 days, set seasonal_analogue = None.
  4. Compute lag_days = (target_end_date - last_obs_date).days.
  5. If lag_days <= 28: alpha = 0.8 (weight on persistence).
     Else: alpha = 0.2 (weight on seasonal analogue).
  6. If seasonal_analogue is None: forecast = last_obs_val (pure persistence).
     Else: forecast = alpha * last_obs_val + (1 - alpha) * seasonal_analogue_val.
  7. Ensure forecast is finite and nonnegative (clip to 0 if negative).

Applicability: Both short-lag (14-day gap) and long-lag (up to 203-day gap) origins.
For short-lag origins, the last observation is highly predictive and gets 80% weight.
For long-lag origins, the last observation is from a different season phase, so the
seasonal analogue gets 80% weight.

Deviation from parent: The parent used a uniform seasonal ratio mechanism that
underperformed the persistence baseline (MAE 437.50 vs 407.74). This direction
replaces the ratio with a simpler lag-dependent convex blend that gives more
weight to persistence for short-lag origins and more weight to the seasonal
analogue for long-lag origins.
"""

import json
import os
import pandas as pd
import numpy as np


def main():
    # Read inputs
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open("./input/task.json") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Handle edge case: fewer than 2 rows
    if len(df) < 2:
        forecast = float(df.iloc[-1]["admissions"]) if len(df) == 1 else 0.0
        if not np.isfinite(forecast) or forecast < 0:
            forecast = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": forecast}, f)
        return

    # Step 2: last_obs = last row
    last_obs = df.iloc[-1]
    last_obs_date = last_obs["date"]
    last_obs_val = float(last_obs["admissions"])

    # Step 4: Compute lag_days
    lag_days = (target_end_date - last_obs_date).days

    # Step 3: Find seasonal_analogue = row closest to (target_end_date - 364 days)
    seasonal_target = target_end_date - pd.Timedelta(days=364)
    date_diffs = (df["date"] - seasonal_target).abs()
    idx = date_diffs.idxmin()
    seasonal_analogue_val = float(df.loc[idx, "admissions"])
    seasonal_gap = int(date_diffs.min().days)

    # Step 5: Determine alpha based on lag
    if lag_days <= 28:
        alpha = 0.8
    else:
        alpha = 0.2

    # Step 6: Compute forecast
    if seasonal_gap > 21:
        # No reliable seasonal analogue, use pure persistence
        forecast = last_obs_val
    else:
        forecast = alpha * last_obs_val + (1 - alpha) * seasonal_analogue_val

    # Step 7: Ensure finite and nonnegative
    forecast = float(forecast)
    if not np.isfinite(forecast) or forecast < 0:
        forecast = 0.0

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
