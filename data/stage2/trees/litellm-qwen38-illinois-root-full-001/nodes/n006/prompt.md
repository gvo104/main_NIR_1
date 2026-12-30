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

sample_id: n006. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n002-d000", "hypothesis": "The parent's linear trend extrapolation fails in long-lag regimes (predicts ~0 for November from a declining spring trend) and adds noise in short-lag. Same-week-last-year (SWLY) provides the correct seasonal level. Blending SWLY with recent trend at short lag and relying on SWLY at long lag should reduce MAE below both persistence (275.2) and the parent (278.5).", "implementation_instructions": "1. Read history.csv and task.json. Parse target_end_date. 2. Compute swly_date = target_end_date - 364 days. Find the row in history whose date is closest to swly_date (within ±7 days). If found, swly_value = that row's admissions; else swly_value = None. 3. Compute recent trend forecast: take last min(6, n) observations, fit OLS linear trend, extrapolate to target_end_date, clamp to >=0. Call this trend_forecast. 4. Compute lag_days = (target_end_date - last_obs_date).days. 5. If swly_value is not None: if lag_days <= 28: forecast = 0.5*swly_value + 0.5*trend_forecast; elif lag_days <= 60: forecast = 0.7*swly_value + 0.3*trend_forecast; else: forecast = swly_value. 6. If swly_value is None (fallback): forecast = trend_forecast if n>=3 else last_obs_value. 7. Clamp forecast to >= 0. Write to ./working/prediction.json.", "rationale": "The parent (MAE 278.5) is worse than the persistence baseline (MAE 275.2), indicating trend extrapolation is net negative. For the 7 long-lag origins (161-203 day gap), the parent extrapolates a spring decline to November, yielding clamped-0 forecasts while actual November flu admissions are 50-100+. The calendar_rows in the fixed inputs confirm same-week-last-year values exist (e.g., 2023-11-18=72 for target 2024-11-16).", "title": "Same-Week-Last-Year with Lag-Adaptive Blending", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "SWLY date for target 2024-11-16 is 2023-11-18 (value 72). Since lag=203>60, forecast should equal 72 (the SWLY value), not the parent's clamped-0 trend extrapolation."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 216}, {"date": "2024-03-30", "admissions": 204}, {"date": "2024-04-06", "admissions": 182}, {"date": "2024-04-13", "admissions": 186}, {"date": "2024-04-20", "admissions": 122}, {"date": "2024-04-27", "admissions": 86}], "calendar_rows": [{"date": "2023-11-18", "admissions": 72}, {"date": "2023-04-29", "admissions": 19}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 278.51646258503405. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Recent Linear Trend Extrapolation for weekly Illinois influenza hospital admissions.

Mechanism:
  - Take the last min(6, available) observations from history.csv.
  - Fit a linear trend y = a + b*x via OLS where x = 0,1,...,n-1.
  - Extrapolate to target_end_date using weeks_ahead = (target_end_date - last_obs_date).days / 7.0.
  - Forecast = a + b*(n-1 + weeks_ahead), clamped to >= 0.
  - Fallback to last observation if fewer than 3 points available.

Applicability:
  - Most reliable in short-lag (in-season, trending) regimes.
  - In long-lag (gap > 60 days), extrapolation from a declining spring trend
    typically yields a negative value clamped to 0, serving as a conservative lower bound.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Ensure output directory exists
    os.makedirs("./working", exist_ok=True)

    # Get last min(6, available) observations
    n_avail = len(history)
    n_use = min(6, n_avail)
    recent = history.iloc[-n_use:].reset_index(drop=True)

    last_obs_date = recent["date"].iloc[-1]
    last_obs_value = float(recent["admissions"].iloc[-1])

    # Fallback if fewer than 3 observations
    if n_use < 3:
        forecast = last_obs_value
    else:
        y = recent["admissions"].values.astype(float)
        x = np.arange(n_use, dtype=float)

        # OLS: y = a + b*x
        x_mean = x.mean()
        y_mean = y.mean()
        Sxx = np.sum((x - x_mean) ** 2)
        Sxy = np.sum((x - x_mean) * (y - y_mean))

        if Sxx == 0:
            b = 0.0
            a = y_mean
        else:
            b = Sxy / Sxx
            a = y_mean - b * x_mean

        weeks_ahead = (target_end_date - last_obs_date).days / 7.0
        forecast = a + b * (n_use - 1 + weeks_ahead)
        forecast = max(0.0, forecast)

    # Write output
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(forecast)}, f)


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
