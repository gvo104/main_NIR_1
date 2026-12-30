

```python
"""
Lag-Adaptive Blend of Holt-Winters and Seasonal Naive for weekly Illinois influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json. Parse target_end_date.
  2. Compute HW forecast using parent's exact logic:
     - Resample to weekly Saturday frequency, fill gaps with linear interpolation + ffill.
     - If >= 105 obs: ExponentialSmoothing(trend='add', seasonal='add', seasonal_periods=52).
     - If < 105 obs: ExponentialSmoothing(trend='add', damped_trend=True) fallback.
  3. Compute Seasonal Naive (SN) forecast:
     - ly_target = nearest Saturday in history to (target_end_date - 364 days)
     - ly_ref = nearest Saturday in history to (last_obs_date - 364 days)
     - scale = last_obs_value / ly_ref if ly_ref > 0 else 1.0
     - sn_forecast = ly_target_value * scale
     - If ly_target not found (nearest date > 14 days away), sn_forecast = hw_forecast (degenerate).
  4. Compute lag_days = (target_end_date - last_obs_date).days
  5. Blend weights:
     - If lag_days <= 21: w_hw=0.8, w_sn=0.2
     - If lag_days > 21: w_hw=0.3, w_sn=0.7
  6. forecast = w_hw * hw_forecast + w_sn * sn_forecast
  7. Clamp to >= 0.
  8. Write to ./working/prediction.json.

Applicability:
  - Short-lag origins (in-season, ~14 day lag): HW dominates (0.8 weight) since recent
    in-season data is informative and the seasonal component provides correct level.
  - Long-lag origins (23-29 week extrapolation): SN dominates (0.7 weight) since a direct
    calendar lookup scaled by observed intensity change is more reliable than parametric
    additive-seasonal extrapolation over many weeks.

Deviation from planner:
  - None material. The implementation follows the planner's instructions exactly.
  - A 14-day tolerance is used to determine if ly_target is "not found" (history too short
    to cover the prior-year date). For weekly Saturday data, an exact or near-exact match
    is expected when the date exists in history.
"""

import json
import os
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def main():
    # Read inputs
    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Ensure output directory exists
    os.makedirs("./working", exist_ok=True)

    # Sort by date and remove potential duplicates (keep last)
    history = (
        history.sort_values("date")
        .drop_duplicates(subset="date", keep="last")
        .reset_index(drop=True)
    )

    last_obs_date = history["date"].iloc[-1]
    last_obs_value = float(history["admissions"].iloc[-1])

    # --- HW Forecast (parent logic) ---
    first_date = history["date"].iloc[0]
    last_date = history["date"].iloc[-1]

    full_range = pd.date_range(start=first_date, end=last_date, freq="W-SAT")
    series = history.set_index("date")["admissions"].reindex(full_range)
    series = series.interpolate(method="linear", limit_direction="both")
    series = series.ffill()

    y = series.values.astype(float)
    n_obs = len(y)

    steps = (target_end_date - last_date).days // 7

    if steps <= 0:
        hw_forecast = float(y[-1])
    elif n_obs >= 105:
        try:
            model = ExponentialSmoothing(
                y,
                trend="add",
                seasonal="add",
                seasonal_periods=52,
                initialization_method="estimated",
            )
            fit = model.fit()
            hw_forecast = float(fit.forecast(steps)[-1])
        except Exception:
            model = ExponentialSmoothing(
                y, trend="add", damped_trend=True, initialization_method="estimated"
            )
            fit = model.fit()
            hw_forecast = float(fit.forecast(steps)[-1])
    else:
        model = ExponentialSmoothing(
            y, trend="add", damped_trend=True, initialization_method="estimated"
        )
        fit = model.fit()
        hw_forecast = float(fit.forecast(steps)[-1])

    hw_forecast = max(0.0, hw_forecast)

    # --- Seasonal Naive Forecast ---
    ly_target_date = target_end_date - pd.Timedelta(days=364)
    ly_ref_date = last_obs_date - pd.Timedelta(days=364)

    dates = pd.DatetimeIndex(history["date"].values)
    values = history["admissions"].values.astype(float)

    # Find nearest observation to ly_target_date
    target_diffs = np.abs((dates - ly_target_date).days).values
    target_idx = int(np.argmin(target_diffs))
    ly_target_value = float(values[target_idx])

    # Find nearest observation to ly_ref_date
    ref_diffs = np.abs((dates - ly_ref_date).days).values
    ref_idx = int(np.argmin(ref_diffs))
    ly_ref_value = float(values[ref_idx])

    # If ly_target is too far from history, use degenerate (SN = HW)
    if target_diffs[target_idx] > 14:
        sn_forecast = hw_forecast
    else:
        if ly_ref_value > 0:
            scale = last_obs_value / ly_ref_value
        else:
            scale = 1.0
        sn_forecast = ly_target_value * scale

    sn_forecast = max(0.0, sn_forecast)

    # --- Lag-Adaptive Blend ---
    lag_days = (target_end_date - last_obs_date).days

    if lag_days <= 21:
        w_hw = 0.8
        w_sn = 0.2
    else:
        w_hw = 0.3
        w_sn = 0.7

    forecast = w_hw * hw_forecast + w_sn * sn_forecast
    forecast = max(0.0, forecast)

    # Write output
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(forecast)}, f)


if __name__ == "__main__":
    main()
```