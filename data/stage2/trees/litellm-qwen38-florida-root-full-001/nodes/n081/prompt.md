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

sample_id: n081. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n039-d001", "hypothesis": "Averaging admissions over a +/-2-week window around the year-ago target date reduces variance in the seasonal component compared to using a single closest row. This is especially beneficial for long-lag origins where the seasonal analogue dominates the forecast (weight 0.8). Expected effect: lower MAE on the 7 long-lag origins by smoothing out week-to-week noise in the seasonal reference.", "implementation_instructions": "1. Read history.csv and task.json. Compute lag_days and last_obs_val as in the parent.\n2. Compute seasonal_target = target_end_date - 364 days.\n3. Multi-week seasonal analogue: select all rows with dates in [seasonal_target - 14 days, seasonal_target + 14 days]. If count >= 2, seasonal_analogue = mean of their admissions. If count == 1, use that single value. If count == 0, find the single closest row (current behavior) and use its value; if gap > 21 days, set seasonal_gap > 21 flag.\n4. For short-lag (lag_days <= 28): compute trend_forecast via OLS on last 4 (as in parent). CV-based alpha (0.5 or 0.8). forecast = alpha*trend_forecast + (1-alpha)*seasonal_analogue (or pure trend if seasonal_gap > 21).\n5. For long-lag (lag_days > 28): forecast = 0.2*last_obs_val + 0.8*seasonal_analogue (or pure last_obs if seasonal_gap > 21).\n6. Fallback: if len(df) == 0, forecast = 0. If len(df) < 3 and short-lag, use persistence.\n7. Clip to [0, inf), write to ./working/prediction.json.", "rationale": "In the long_lag check case, the seasonal analogue is a single point (2023-11-18: 652) that carries 80% weight in the forecast. The full history (83 rows spanning Oct 2022 to Apr 2024) contains multiple weeks around mid-November 2023, so averaging over a +/-2-week window is feasible and would reduce the impact of any single-week anomaly in the reference season.", "title": "Multi-week seasonal analogue averaging", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18"], "expected": "The seasonal_analogue used in the forecast should equal the mean of all history rows with dates in [2023-11-03, 2023-12-01] (i.e., +/-14 days around 2023-11-17), which includes 2023-11-18:652 and any adjacent weeks present in the 83-row history. This multi-week mean should differ from the single-point value 652 unless only one row falls in the window."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}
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
