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

sample_id: n039. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n018-d001", "hypothesis": "Fitting a linear trend to the last 4 observations and extrapolating to the target date captures the epidemic trajectory (growth or decline) rather than assuming the last value persists. Expected effect: better forecasts when the epidemic is in a clear trend phase over the 2-week gap.", "implementation_instructions": "1. Read history.csv and task.json. 2. Compute lag_days. 3. For short-lag (lag_days <= 28): take last min(4, len(df)) admissions values. Assign x = [0, 1, ..., n-1] (weekly indices). Fit linear regression y = a + b*x via numpy polyfit or manual least squares. Compute x_target = (target_end_date - last_obs_date).days / 7. trend_forecast = a + b * x_target. If trend_forecast < 0, clip to 0. 4. For long-lag: use last_obs_val as in parent (alpha=0.2). 5. Keep the same seasonal analogue logic (single closest row to target-364d, gap check). 6. For short-lag: compute CV of the same 4 values; if CV > 0.5 alpha=0.5 else alpha=0.8. forecast = alpha * trend_forecast + (1-alpha) * seasonal_analogue_val. 7. Fallback: if fewer than 3 observations, use last_obs_val as persistence (no trend). If seasonal gap > 21 days, use pure persistence (trend_forecast or last_obs). 8. Clip to [0, inf).", "rationale": "In the short_lag case, the last 4 values are [135, 113, 101, 347] at weekly intervals. The parent uses only the last value (347) as the persistence component. A linear fit through these 4 points has slope ≈ 62.4/week, extrapolating 2 weeks ahead to ≈ 392, which accounts for the upward trajectory rather than freezing at the last point.", "title": "Linear trend extrapolation for short-lag persistence", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"], "expected": "Trend on last 4 [135,113,101,347] extrapolated 2 weeks ahead ≈ 392; forecast = 0.5*392 + 0.5*701 ≈ 546.5 (differs from parent's 524 which uses last_obs=347)"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 371.8142857142857. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Volatility-adaptive blend of persistence and seasonal analogue for weekly Florida influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json.
  2. Compute lag_days = (target_end_date - last_obs_date).days.
  3. For short-lag (lag_days <= 28): take the last min(4, len(df)) admissions values.
     Compute CV = np.std(values) / np.mean(values) (population std).
     If CV > 0.5, set alpha = 0.5; else alpha = 0.8.
     Fallback: if fewer than 2 values or mean is zero, default alpha = 0.8.
  4. For long-lag (lag_days > 28): alpha = 0.2 (unchanged from parent).
  5. Find seasonal_analogue = row closest to (target_end_date - 364 days).
     If gap > 21 days, set seasonal_analogue = None.
  6. If seasonal_analogue is None: forecast = last_obs_val (pure persistence fallback).
  7. Else: forecast = alpha * last_obs_val + (1 - alpha) * seasonal_analogue_val.
  8. Clip to [0, inf). Write to ./working/prediction.json.

Applicability: Both short-lag (14-day gap) and long-lag (up to 203-day gap) origins.
The key improvement over the parent is that when recent observations are highly volatile
(CV > 0.5), the last observation is a less reliable predictor and the seasonal analogue
should carry more weight (alpha reduced from 0.8 to 0.5).

Deviation from parent: The parent used a fixed alpha=0.8 for all short-lag origins.
This direction adapts alpha based on the coefficient of variation of the last 4 observations,
reducing the weight on the last observation when it appears to be an outlier relative
to the recent level.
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

    # Step 3: Compute lag_days
    lag_days = (target_end_date - last_obs_date).days

    # Step 4: Find seasonal_analogue = row closest to (target_end_date - 364 days)
    seasonal_target = target_end_date - pd.Timedelta(days=364)
    date_diffs = (df["date"] - seasonal_target).abs()
    idx = date_diffs.idxmin()
    seasonal_analogue_val = float(df.loc[idx, "admissions"])
    seasonal_gap = int(date_diffs.min().days)

    # Step 5: Determine alpha based on lag and volatility
    if lag_days <= 28:
        # Short-lag: volatility-adaptive alpha
        n_vals = min(4, len(df))
        recent_values = df["admissions"].iloc[-n_vals:].values.astype(float)
        if len(recent_values) >= 2 and np.mean(recent_values) > 0:
            cv = np.std(recent_values) / np.mean(recent_values)  # population std
            if cv > 0.5:
                alpha = 0.5
            else:
                alpha = 0.8
        else:
            alpha = 0.8
    else:
        # Long-lag: fixed alpha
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
