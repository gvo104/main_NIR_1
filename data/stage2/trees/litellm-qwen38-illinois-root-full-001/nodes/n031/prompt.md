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

sample_id: n031. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n014-d001", "hypothesis": "A full additive Holt-Winters model (level + trend + annual seasonal component, period=52) smooths the seasonal pattern across all available data rather than relying on a single SWLY point. For short-lag forecasts (2 weeks ahead), the model's local level and trend track recent momentum while the seasonal index provides a smoothed seasonal baseline, reducing sensitivity to single-week noise in the SWLY reference.", "implementation_instructions": "1. Read history.csv, parse dates, sort ascending. Read task.json for target_end_date. 2. Compute lag_days = (target_end_date - last_obs_date).days. 3. If lag_days ≤ 28 and n ≥ 105 (at least 2 full annual cycles): a) Fit statsmodels.tsa.holtwinters.ExponentialSmoothing with trend='add', seasonal='add', seasonal_periods=52, initialization_method='estimated'. b) steps_ahead = ceil(lag_days / 7). c) forecast = model.fit().forecast(steps_ahead).iloc[-1]. d) If fitting raises any exception, fall back to parent's 0.5*SWLY + 0.5*trend blend. 4. If lag_days ≤ 28 but n < 105: use parent's approach (0.5*SWLY + 0.5*trend, where trend is 4-week linear extrapolation). 5. If lag_days > 28: use SWLY only (find row closest to target_end_date - 364 days within ±7 days). If no SWLY, use 4-week trend. 6. Clamp forecast to ≥ 0. 7. Write {\"prediction\": forecast} to ./working/prediction.json. Fallback: if ExponentialSmoothing fails to converge or produces NaN, catch the exception and use the parent's SWLY+trend blend as the forecast.", "rationale": "The parent uses a single SWLY point (2023-11-25=102) as the seasonal reference. Adjacent weeks in the same season show high variability (2023-11-11=54 vs 2023-11-25=102), meaning the single-point SWLY is noisy. An ETS model estimates the seasonal index for late November from all available November weeks across years, providing a more stable seasonal baseline.", "title": "Holt-Winters ETS with Annual Seasonality", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "forecast > 34 (the last observed value at 2024-11-09) because the clearly positive trend in the recent series (5→12→27→34) yields a positive ETS trend component, pushing the 2-step-ahead forecast above the last observation"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 233.8457142857143. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Same-Week-Last-Year (SWLY) with Lag-Adaptive Blending for weekly Illinois influenza hospital admissions.

Mechanism:
  1. Compute swly_date = target_end_date - 364 days (one year in weeks).
  2. Find the row in history closest to swly_date (within ±7 days). If found, use its admissions as swly_value.
  3. Compute a recent linear trend forecast from the last min(4, n) observations, extrapolated to target_end_date.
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
  - The 4-week trend window captures local slope more accurately during seasonal acceleration
    or deceleration, reducing systematic under-prediction during ramps and over-prediction
    during declines compared to a 6-week window.

Deviation from parent:
  - Changed n_use from min(6, n) to min(4, n) for the trend window.
  - Rationale: During seasonal acceleration (early flu ramp) or deceleration (post-peak decline),
    a 6-week linear fit averages over curvature and underestimates the current slope.
    A 4-week window captures the local trajectory more accurately.
  - All other logic (SWLY, blend weights, clamping, fallback) remains identical.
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

    # Step 2: Compute trend forecast from last min(4, n) observations
    n_use = min(4, n)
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
