

```python
"""
Multi-year same-week average for long-lag forecasts of weekly Illinois influenza
hospital admissions.

Mechanism:
  1. Read history.csv and task.json. Parse dates, sort ascending.
  2. Compute lag_days = (target_end_date - last_obs_date).days.
  3. If lag_days <= 28:
     a) If n >= 105: Fit Holt-Winters ETS (additive trend, additive seasonal,
        period=52). Forecast steps_ahead = ceil(lag_days/7) weeks ahead.
     b) If n < 105: Use SWLY + trend blend
        (0.5*SWLY + 0.5*trend for lag<=28, 0.7*SWLY+0.3*trend for lag<=60).
  4. If lag_days > 28:
     a) For k = 1, 2, 3: compute ref_date_k = target_end_date - 364*k days.
        Find the observation closest to ref_date_k within ±7 days.
     b) Collect all found values into seasonal_values.
     c) If len(seasonal_values) >= 2: forecast = mean(seasonal_values)
     d) If len(seasonal_values) == 1: forecast = seasonal_values[0]
     e) If len(seasonal_values) == 0: fallback to 4-week trend extrapolation.
  5. Clamp forecast to >= 0.
  6. Write {"prediction": forecast} to ./working/prediction.json.

Applicability:
  - For long-lag forecasts (>28 days), the target is far in the future and the
    seasonal pattern dominates. Averaging the same calendar week across all
    available years reduces variance from a single year's atypical flu severity.
  - For short-lag forecasts (<=28 days), the ETS model or SWLY+trend blend
    provides local level and momentum tracking.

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
    """SWLY + lag-adaptive trend blend for short-lag forecasts."""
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


def multi_year_swly(history, target_end_date, max_years=3):
    """
    Find same-week values across multiple years back.
    For k = 1..max_years, find the observation closest to
    target_end_date - 364*k days within ±7 days.
    Returns list of found values.
    """
    seasonal_values = []
    for k in range(1, max_years + 1):
        ref_date = target_end_date - pd.Timedelta(days=364 * k)
        date_diffs = (history["date"] - ref_date).abs()
        min_diff_idx = date_diffs.idxmin()
        min_diff = date_diffs.loc[min_diff_idx]
        if min_diff <= pd.Timedelta(days=7):
            seasonal_values.append(float(history.loc[min_diff_idx, "admissions"]))
    return seasonal_values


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

    if lag_days <= 28:
        # Short-lag branch
        if n >= 105:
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
        else:
            forecast = parent_blend(history, target_end_date)
    else:
        # Long-lag branch: multi-year same-week average
        seasonal_values = multi_year_swly(history, target_end_date, max_years=3)
        if len(seasonal_values) >= 2:
            forecast = float(np.mean(seasonal_values))
        elif len(seasonal_values) == 1:
            forecast = seasonal_values[0]
        else:
            forecast = compute_trend_forecast(history, target_end_date)

    forecast = max(0.0, float(forecast))

    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```