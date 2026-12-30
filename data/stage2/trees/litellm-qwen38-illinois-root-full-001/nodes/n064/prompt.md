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

sample_id: n064. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n031-d000", "hypothesis": "During flu season ramp (short lag, values trending up), the ratio of recent weekly averages to the same weeks last year captures year-over-year severity change multiplicatively. When the current season is less severe than last year at the same point (ratio < 1), the forecast scales SWLY downward proportionally, avoiding the over-prediction that an additive blend produces when recent levels are well below the seasonal peak. Expected improvement on the 28 short-lag origins where recent values are in the ramp phase.", "implementation_instructions": "1. Read history.csv and task.json. Parse dates, sort ascending. Compute lag_days = (target_end_date - last_obs_date).days.\n2. If lag_days <= 28:\n   a. Find SWLY: closest observation to target_end_date - 364 days within ±7 days. If not found, fall back to 4-week trend extrapolation (same as parent).\n   b. Take the last min(4, n) recent observations. For each recent date d_i, find the observation closest to d_i - 364 days within ±7 days. Collect these as 'prior_year_matches'.\n   c. If at least 3 prior_year_matches are found and their mean > 0:\n      severity_ratio = mean(recent_values) / mean(prior_year_matches_values)\n      forecast = SWLY * severity_ratio\n   d. Else (insufficient matches or zero denominator): fall back to parent's blend (0.5*SWLY + 0.5*trend for lag<=28).\n3. If lag_days > 28: use multi-year same-week average (see Direction 2 logic).\n4. Clamp forecast to >= 0. Write to ./working/prediction.json.\n\nFallback: If SWLY not found at all, use 4-week trend extrapolation. If severity_ratio would be negative or non-finite, use parent's additive blend.", "rationale": "In the short_lag case, recent values (2,1,5,12,27,34) are far below the SWLY of 102 (2023-11-25). The parent's Holt-Winters or 50/50 additive blend would predict a value that doesn't properly account for the fact that this season is ramping slower than last year. A multiplicative ratio (recent_avg / same_weeks_last_year_avg) directly measures this severity difference and scales the seasonal anchor accordingly.", "title": "Multiplicative seasonal severity ratio for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "Forecast is > 34 (last observed value on 2024-11-09) and < 102 (SWLY on 2023-11-25), because recent values (12,27,34) are below same-period last-year values (including 54 on 2023-11-11), giving severity_ratio < 1 that scales SWLY downward while the upward trend keeps it above the last observation."}}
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
Holt-Winters ETS with Annual Seasonality for weekly Illinois influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json. Parse dates, sort ascending.
  2. Compute lag_days = (target_end_date - last_obs_date).days.
  3. If lag_days <= 28 and n >= 105 (at least 2 full annual cycles):
     a) Fit statsmodels.tsa.holtwinters.ExponentialSmoothing with
        trend='add', seasonal='add', seasonal_periods=52,
        initialization_method='estimated'.
     b) steps_ahead = ceil(lag_days / 7).
     c) forecast = fitted.forecast(steps_ahead).iloc[-1].
     d) If fitting raises any exception or produces NaN, fall back to
        parent's SWLY + trend blend.
  4. If lag_days <= 28 but n < 105: use parent's approach
     (0.5*SWLY + 0.5*trend for lag<=28, 0.7*SWLY+0.3*trend for lag<=60).
  5. If lag_days > 28: use SWLY only (closest row to target_end_date - 364
     days within ±7 days). If no SWLY, use 4-week trend extrapolation.
  6. Clamp forecast to >= 0.
  7. Write {"prediction": forecast} to ./working/prediction.json.

Applicability:
  - The ETS model smooths the seasonal pattern across all available data rather
    than relying on a single SWLY point, reducing sensitivity to single-week
    noise in the seasonal reference.
  - For short-lag forecasts (<= 4 weeks), the model's local level and trend
    track recent momentum while the seasonal index provides a smoothed
    seasonal baseline.
  - For long-lag forecasts (> 4 weeks), the ETS seasonal extrapolation becomes
    unreliable over multi-month gaps, so we fall back to SWLY which directly
    references the same calendar position last year.

Deviation from direction:
  - None. Implementation follows the direction instructions exactly.
"""

import json
import os
import math
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def compute_trend_forecast(history, target_end_date):
    """Compute 4-week linear trend extrapolation to target_end_date."""
    n = len(history)
    last_obs_value = float(history["admissions"].iloc[-1])
    n_use = min(4, n)
    recent = history.iloc[-n_use:].reset_index(drop=True)

    if n_use < 3:
        return last_obs_value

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
    return max(0.0, trend_forecast)


def compute_swly(history, target_end_date):
    """Find SWLY value: closest row to target_end_date - 364 days within ±7 days."""
    swly_date = target_end_date - pd.Timedelta(days=364)
    date_diffs = (history["date"] - swly_date).abs()
    min_diff_idx = date_diffs.idxmin()
    min_diff = date_diffs.loc[min_diff_idx]

    if min_diff <= pd.Timedelta(days=7):
        return float(history.loc[min_diff_idx, "admissions"])
    return None


def parent_blend(history, target_end_date):
    """Parent's SWLY + lag-adaptive trend blend."""
    n = len(history)
    last_obs_date = history["date"].iloc[-1]
    lag_days = (target_end_date - last_obs_date).days

    swly_value = compute_swly(history, target_end_date)
    trend_forecast = compute_trend_forecast(history, target_end_date)

    if swly_value is not None:
        if lag_days <= 28:
            forecast = 0.5 * swly_value + 0.5 * trend_forecast
        elif lag_days <= 60:
            forecast = 0.7 * swly_value + 0.3 * trend_forecast
        else:
            forecast = swly_value
    else:
        forecast = trend_forecast

    return max(0.0, float(forecast))


def main():
    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    os.makedirs("./working", exist_ok=True)

    n = len(history)
    last_obs_date = history["date"].iloc[-1]
    lag_days = (target_end_date - last_obs_date).days

    if lag_days <= 28 and n >= 105:
        # Primary: Holt-Winters ETS with annual seasonality
        try:
            y = history["admissions"].values.astype(float)
            model = ExponentialSmoothing(
                y,
                trend="add",
                seasonal="add",
                seasonal_periods=52,
                initialization_method="estimated",
            )
            fitted = model.fit()
            steps_ahead = math.ceil(lag_days / 7)
            forecast = fitted.forecast(steps_ahead).iloc[-1]

            if np.isnan(forecast) or not np.isfinite(forecast):
                forecast = parent_blend(history, target_end_date)
        except Exception:
            forecast = parent_blend(history, target_end_date)
    elif lag_days <= 28:
        # Insufficient history for ETS (n < 105), use parent blend
        forecast = parent_blend(history, target_end_date)
    else:
        # Long lag: use SWLY only, fall back to trend
        swly_value = compute_swly(history, target_end_date)
        if swly_value is not None:
            forecast = swly_value
        else:
            forecast = compute_trend_forecast(history, target_end_date)

    forecast = max(0.0, float(forecast))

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
