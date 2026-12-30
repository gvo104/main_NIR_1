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

sample_id: n014. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n006-d000", "hypothesis": "During seasonal acceleration (early flu ramp) or deceleration (post-peak decline), a 6-week linear fit averages over curvature and underestimates the current slope. A 4-week window captures the local trajectory more accurately, reducing systematic under-prediction during ramps and over-prediction during declines. Expected benefit: ~5-10 MAE reduction on the 28 short-lag origins where the season is typically in a dynamic phase.", "implementation_instructions": "Modify the trend calculation in the parent code: change n_use from min(6, n) to min(4, n). Keep all other logic identical (same OLS fit, same weeks_ahead extrapolation, same blend weights, same SWLY logic, same clamping). Required inputs: history.csv (last 4 rows for trend), task.json (target_end_date). Fallback: if n < 3, use last observation as trend (same as parent). If n == 3 or 4, use all available points. The 4-point linear fit is well-determined (2 parameters, 4 observations) and stable.", "rationale": "In the short_lag case, the 6-week slope is 7/week (points: 2,1,5,12,27,34) but the 4-week slope is 10.2/week (points: 5,12,27,34) and the 3-week slope is 11/week. The season is clearly accelerating, and the 6-week window dilutes the current momentum. The parent's trend of 45 underestimates the trajectory; a 4-week trend gives ~55, which is more consistent with the observed acceleration pattern.", "title": "4-Week Trend Window for Local Slope Capture", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-19", "2024-10-26", "2024-11-09"], "expected": "The 4-week trend (slope ~10.2/week from values 5,12,27,34) yields a trend forecast of ~55 vs the parent's ~45, producing a final blended forecast of ~79 vs the parent's ~74."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 242.7112925170068. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Same-Week-Last-Year (SWLY) with Lag-Adaptive Blending for weekly Illinois influenza hospital admissions.

Mechanism:
  1. Compute swly_date = target_end_date - 364 days (one year in weeks).
  2. Find the row in history closest to swly_date (within ±7 days). If found, use its admissions as swly_value.
  3. Compute a recent linear trend forecast from the last min(6, n) observations, extrapolated to target_end_date.
  4. Blend based on lag_days = (target_end_date - last_obs_date).days:
     - lag_days <= 28: 0.5 * swly + 0.5 * trend
     - lag_days <= 60: 0.7 * swly + 0.3 * trend
     - lag_days > 60:  swly only
  5. If no SWLY value found, fall back to trend_forecast (or last observation if n < 3).
  6. Clamp to >= 0.

Applicability:
  - In long-lag regimes (spring-to-winter gap), linear trend extrapolation fails badly
    (predicts ~0 from a declining spring trend). SWLY provides the correct seasonal level.
  - In short-lag regimes, blending SWLY with recent trend captures both seasonal level and
    current momentum.
  - This should outperform both pure persistence (MAE 275.2) and pure trend extrapolation
    (parent MAE 278.5).

Deviation from parent:
  - Replaces the sole reliance on linear trend extrapolation with a SWLY anchor,
    blended adaptively based on how far the last observation lags the target date.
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

    n = len(history)
    last_obs_date = history["date"].iloc[-1]
    last_obs_value = float(history["admissions"].iloc[-1])

    # Step 1: Find SWLY value
    swly_date = target_end_date - pd.Timedelta(days=364)
    date_diffs = (history["date"] - swly_date).abs()
    min_diff_idx = date_diffs.idxmin()
    min_diff = date_diffs.loc[min_diff_idx]

    if min_diff <= pd.Timedelta(days=7):
        swly_value = float(history.loc[min_diff_idx, "admissions"])
    else:
        swly_value = None

    # Step 2: Compute trend forecast from last min(6, n) observations
    n_use = min(6, n)
    recent = history.iloc[-n_use:].reset_index(drop=True)

    if n_use < 3:
        trend_forecast = last_obs_value
    else:
        y = recent["admissions"].values.astype(float)
        x = np.arange(n_use, dtype=float)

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

        weeks_ahead = (target_end_date - recent["date"].iloc[-1]).days / 7.0
        trend_forecast = a + b * (n_use - 1 + weeks_ahead)
        trend_forecast = max(0.0, trend_forecast)

    # Step 3: Lag-adaptive blending
    lag_days = (target_end_date - last_obs_date).days

    if swly_value is not None:
        if lag_days <= 28:
            forecast = 0.5 * swly_value + 0.5 * trend_forecast
        elif lag_days <= 60:
            forecast = 0.7 * swly_value + 0.3 * trend_forecast
        else:
            forecast = swly_value
    else:
        # Fallback: no SWLY available, use trend
        forecast = trend_forecast

    # Step 4: Clamp to nonnegative
    forecast = max(0.0, float(forecast))

    # Write output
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
