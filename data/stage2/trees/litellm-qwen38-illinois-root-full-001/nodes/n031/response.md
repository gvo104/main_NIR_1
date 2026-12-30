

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
                trend='add',
                seasonal='add',
                seasonal_periods=52,
                initialization_method='estimated'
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