

```python
"""
R²-adaptive SWLY/Trend blend with linear trend.

Mechanism:
  1. Read history.csv and task.json. Compute swly_date = target_end_date - 364 days.
     Find the closest row within ±7 days for swly_value.
  2. Compute a linear trend from the last min(6, n) observations via OLS:
     y = a + b*x where x = arange(n_use).
     Compute R² = 1 - SS_res/SS_tot (guard SS_tot=0 → R²=0).
     weeks_ahead = (target_end_date - last_recent_date).days / 7.0
     trend_forecast = max(0, a + b*(n_use - 1 + weeks_ahead)).
  3. For lag_days <= 60: swly_weight = clip(0.6 - 0.4*R², 0.3, 0.7).
     forecast = swly_weight * swly_value + (1 - swly_weight) * trend_forecast.
  4. For lag_days > 60: forecast = swly_value.
  5. If swly_value is None: forecast = trend_forecast.
  6. Clamp to >= 0. Write prediction.json.

Fallback: if n_use < 3, trend_forecast = last_obs_value, R² = 0, swly_weight = 0.7.

Rationale:
  The parent (n033) used a geometric trend during the rising phase, which
  over-extrapolates at a 2-week horizon (3-point compounded rate can triple
  the last observation). This inflates MAE on short-lag origins. Reverting to
  a linear trend and using the fit's R² to set the blend weight reduces
  over-prediction when the trend is noisy and appropriately weights the trend
  when it is reliable.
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

    # Step 2: Compute linear trend from last min(6, n) observations
    n_use = min(6, n)
    recent = history.iloc[-n_use:].reset_index(drop=True)

    if n_use < 3:
        # Fallback
        trend_forecast = last_obs_value
        r_squared = 0.0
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

        # Compute R²
        y_pred = a + b * x
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - y_mean) ** 2)

        if ss_tot == 0:
            r_squared = 0.0
        else:
            r_squared = 1.0 - ss_res / ss_tot

        weeks_ahead = (target_end_date - recent["date"].iloc[-1]).days / 7.0
        trend_forecast = a + b * (n_use - 1 + weeks_ahead)
        trend_forecast = max(0.0, trend_forecast)

    # Step 3: Blend
    lag_days = (target_end_date - last_obs_date).days

    if swly_value is not None:
        if lag_days > 60:
            # Long lag: trend is unreliable, use SWLY only
            forecast = swly_value
        else:
            # R²-adaptive weight
            if n_use < 3:
                swly_weight = 0.7
            else:
                swly_weight = np.clip(0.6 - 0.4 * r_squared, 0.3, 0.7)

            forecast = swly_weight * swly_value + (1.0 - swly_weight) * trend_forecast
    else:
        # No SWLY available, use trend
        forecast = trend_forecast

    # Step 4: Clamp to nonnegative
    forecast = max(0.0, float(forecast))

    # Write output
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```