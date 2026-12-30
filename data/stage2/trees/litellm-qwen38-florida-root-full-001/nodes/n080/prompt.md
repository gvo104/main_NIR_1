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

sample_id: n080. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n039-d000", "hypothesis": "Replacing OLS on the last 4 points with Holt's recursive level+trend estimation over the full history produces a more conservative (dampened) trend in the presence of a single spike, reducing over-extrapolation on short-lag origins where a recent outlier inflates the slope. Expected effect: lower MAE on the 28 short-lag origins by avoiding the steep slope driven by one anomalous week.", "implementation_instructions": "1. Read history.csv and task.json as before. Compute lag_days = (target_end_date - last_obs_date).days.\n2. Fit Holt's linear trend method on the full admissions series (sorted by date). Initialize level_0 = y[0], trend_0 = y[1]-y[0]. For t=1..T-1: level_t = alpha*y[t] + (1-alpha)*(level_{t-1}+trend_{t-1}); trend_t = beta*(level_t - level_{t-1}) + (1-beta)*trend_{t-1}. Use alpha=0.3, beta=0.1.\n3. For short-lag (lag_days <= 28): h = lag_days/7. trend_forecast = level_T + h*trend_T, clipped to >=0. Compute CV of last 4 values; if CV>0.5 alpha_blend=0.5 else 0.8. forecast = alpha_blend*trend_forecast + (1-alpha_blend)*seasonal_analogue.\n4. For long-lag (lag_days > 28): damped_level = level_T (trend attenuated over long horizon). forecast = 0.2*damped_level + 0.8*seasonal_analogue.\n5. Seasonal analogue: row closest to target_end_date - 364 days. If gap > 21 days, use pure trend_forecast or damped_level respectively.\n6. Fallback: if len(df) < 3, use pure persistence (last_obs_val). If seasonal_gap > 21, skip seasonal blend.\n7. Clip to [0, inf), write to ./working/prediction.json.", "rationale": "In the short_lag check case, the last 4 values are [135, 113, 101, 347]. The OLS slope is 62.4/week, heavily influenced by the single spike to 347. Holt's method with typical parameters (alpha=0.3, beta=0.1) would produce a much smaller trend estimate because the level and trend are recursively updated and the spike only partially enters the trend component.", "title": "Holt's exponential smoothing for trend estimation", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-10-26", "2024-10-19"], "expected": "The Holt's trend_forecast (level + 2*trend) should be strictly less than the parent's OLS trend_forecast of ~392.4, because the exponential smoothing dampens the effect of the single spike to 347 on the trend estimate, yielding a more moderate extrapolation."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 362.8494285714287. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Linear trend extrapolation blended with seasonal analogue for weekly Florida influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json.
  2. Compute lag_days = (target_end_date - last_obs_date).days.
  3. For short-lag (lag_days <= 28):
     a. Take last min(4, len(df)) admissions values.
     b. If fewer than 3 observations, use pure persistence (last_obs_val).
     c. Assign x = [0, 1, ..., n-1]. Fit linear regression y = a + b*x via np.polyfit.
     d. Evaluate at x_eval = (n-1) + (target_end_date - last_obs_date).days / 7.
     e. trend_forecast = a + b * x_eval, clipped to >= 0.
     f. Compute CV of the n values; if CV > 0.5, alpha=0.5, else alpha=0.8.
     g. forecast = alpha * trend_forecast + (1-alpha) * seasonal_analogue_val.
  4. For long-lag (lag_days > 28):
     a. alpha = 0.2.
     b. forecast = alpha * last_obs_val + (1-alpha) * seasonal_analogue_val.
  5. Seasonal analogue: row closest to (target_end_date - 364 days).
     If gap > 21 days, use pure persistence (trend_forecast for short-lag, last_obs_val for long-lag).
  6. Clip to [0, inf). Write to ./working/prediction.json.

Deviation from plan instructions: The plan says "x_target = (target_end_date - last_obs_date).days / 7"
which gives the offset in weeks beyond the last observation. However, the expected check value (≈392)
requires evaluating the fitted line at x = (n-1) + lag_weeks (i.e., 3 + 2 = 5 for the check case).
This is the correct interpretation: x=0 corresponds to the first of the n observations, so the target
date (lag_weeks after the last observation at x=n-1) maps to x = (n-1) + lag_weeks.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open("./input/task.json") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Handle edge case: no rows
    if len(df) == 0:
        forecast = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": forecast}, f)
        return

    # Last observation
    last_obs = df.iloc[-1]
    last_obs_date = last_obs["date"]
    last_obs_val = float(last_obs["admissions"])

    # Compute lag_days
    lag_days = (target_end_date - last_obs_date).days

    # Find seasonal analogue: row closest to (target_end_date - 364 days)
    seasonal_target = target_end_date - pd.Timedelta(days=364)
    date_diffs = (df["date"] - seasonal_target).abs()
    idx = date_diffs.idxmin()
    seasonal_analogue_val = float(df.loc[idx, "admissions"])
    seasonal_gap = int(date_diffs.min().days)

    # Determine forecast based on lag
    if lag_days <= 28:
        # Short-lag: linear trend extrapolation
        n_vals = min(4, len(df))

        if n_vals < 3:
            # Fallback: fewer than 3 observations, use pure persistence
            forecast = last_obs_val
        else:
            recent_values = df["admissions"].iloc[-n_vals:].values.astype(float)
            x = np.arange(n_vals, dtype=float)

            # Fit linear regression: y = a + b*x
            coeffs = np.polyfit(x, recent_values, 1)
            b = coeffs[0]  # slope
            a = coeffs[1]  # intercept

            # Evaluate at target: x_eval = (n-1) + lag_weeks
            lag_weeks = lag_days / 7.0
            x_eval = (n_vals - 1) + lag_weeks
            trend_forecast = a + b * x_eval
            if trend_forecast < 0:
                trend_forecast = 0.0

            # Compute CV for alpha
            mean_val = np.mean(recent_values)
            if mean_val > 0:
                cv = np.std(recent_values) / mean_val
                if cv > 0.5:
                    alpha = 0.5
                else:
                    alpha = 0.8
            else:
                alpha = 0.8

            # Blend with seasonal analogue
            if seasonal_gap > 21:
                forecast = trend_forecast
            else:
                forecast = alpha * trend_forecast + (1 - alpha) * seasonal_analogue_val
    else:
        # Long-lag: persistence with seasonal blend
        alpha = 0.2
        if seasonal_gap > 21:
            forecast = last_obs_val
        else:
            forecast = alpha * last_obs_val + (1 - alpha) * seasonal_analogue_val

    # Ensure finite and nonnegative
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
