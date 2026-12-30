

```python
"""
Log1p Seasonal HW for Short-Lag In-Season Forecasts - weekly Illinois influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json. Parse dates, sort, deduplicate, keep only rows on or before issue_date.
  2. Resample to W-SAT from first to last observed date, linear interpolate then ffill.
  3. Compute lag_days = (target_end_date - last_obs_date).days, steps = max(1, lag_days//7) if lag_days>0 else 0.
  4. HW forecast:
     - If max(y) <= 0: hw = 0
     - If lag_days <= 21 and n_obs >= 105: fit ExponentialSmoothing on log1p(y) with
       trend='add', seasonal='add', seasonal_periods=52, initialization_method='estimated';
       forecast steps; hw = expm1(forecast[-1])
     - If log1p fit fails or result is nonfinite: fall back to parent additive HW
       (seasonal when n_obs>=105, damped trend otherwise)
     - Otherwise: parent HW (seasonal when n_obs>=105, damped trend otherwise)
  5. Seasonal Naive with peak-ratio scaling:
     - ly_target = nearest history date to target_end_date - 364d
     - If distance > 14: sn = hw
     - Else: scale = peak(current Oct-Apr season) / peak(prior Oct-Apr season)
     - Fallback to last_obs/ly_ref if either season has < 4 observations
     - sn = max(0, ly_target_value * scale)
  6. Blend: if lag_days <= 21: w_hw=0.8, w_sn=0.2; else w_hw=0.5, w_sn=0.5
  7. Write max(0, finite forecast) to ./working/prediction.json.

Applicability:
  - Short-lag origins (in-season, lag <= 21 days): log1p HW captures proportional ramp
    better than additive offsets when admissions are low and rising rapidly (early season).
  - Long-lag origins: uses parent HW + peak-ratio SN blend with equal weights.

Deviation from planner:
  - None material. Implementation follows planner instructions exactly.
"""

import json
import os
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def get_season_year(date):
    """Get the flu season start year for a given date.
    Season Y runs from October Y through April Y+1.
    """
    if date.month >= 10:
        return date.year
    elif date.month <= 4:
        return date.year - 1
    else:
        return date.year - 1


def fit_hw_parent(y, steps, n_obs):
    """Fit parent additive HW model and return forecast value."""
    if n_obs >= 105:
        try:
            model = ExponentialSmoothing(
                y,
                trend="add",
                seasonal="add",
                seasonal_periods=52,
                initialization_method="estimated",
            )
            fit = model.fit()
            fc = float(fit.forecast(steps)[-1])
            if np.isfinite(fc):
                return fc
        except Exception:
            pass
    # Fallback: damped trend
    model = ExponentialSmoothing(
        y, trend="add", damped_trend=True, initialization_method="estimated"
    )
    fit = model.fit()
    fc = float(fit.forecast(steps)[-1])
    return fc


def main():
    # Read inputs
    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = pd.Timestamp(task["issue_date"])

    os.makedirs("./working", exist_ok=True)

    # Sort, deduplicate, keep only rows on or before issue_date
    history = (
        history.sort_values("date")
        .drop_duplicates(subset="date", keep="last")
        .reset_index(drop=True)
    )
    history = history[history["date"] <= issue_date].reset_index(drop=True)

    # Edge case: very few rows
    if len(history) < 20:
        n = len(history)
        hw_forecast = float(history["admissions"].tail(min(4, n)).mean())
        sn_forecast = hw_forecast
        forecast = max(0.0, hw_forecast)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": float(forecast)}, f)
        return

    last_obs_date = history["date"].iloc[-1]
    last_obs_value = float(history["admissions"].iloc[-1])

    # Resample to W-SAT
    first_date = history["date"].iloc[0]
    last_date = history["date"].iloc[-1]

    full_range = pd.date_range(start=first_date, end=last_date, freq="W-SAT")
    series = history.set_index("date")["admissions"].reindex(full_range)
    series = series.interpolate(method="linear", limit_direction="both")
    series = series.ffill()

    y = series.values.astype(float)
    n_obs = len(y)

    lag_days = (target_end_date - last_date).days
    steps = max(1, lag_days // 7) if lag_days > 0 else 0

    if steps <= 0:
        hw_forecast = float(y[-1])
    elif max(y) <= 0:
        hw_forecast = 0.0
    elif lag_days <= 21 and n_obs >= 105:
        # Log1p HW branch for short-lag in-season forecasts
        try:
            log_y = np.log1p(y)
            model = ExponentialSmoothing(
                log_y,
                trend="add",
                seasonal="add",
                seasonal_periods=52,
                initialization_method="estimated",
            )
            fit = model.fit()
            fc_log = float(fit.forecast(steps)[-1])
            hw_forecast = float(np.expm1(fc_log))
            if not np.isfinite(hw_forecast) or hw_forecast < 0:
                hw_forecast = fit_hw_parent(y, steps, n_obs)
        except Exception:
            hw_forecast = fit_hw_parent(y, steps, n_obs)
    else:
        hw_forecast = fit_hw_parent(y, steps, n_obs)

    hw_forecast = max(0.0, hw_forecast)

    # --- Seasonal Naive Forecast with Peak-Ratio Scaling ---
    ly_target_date = target_end_date - pd.Timedelta(days=364)

    dates = pd.DatetimeIndex(history["date"].values)
    values = history["admissions"].values.astype(float)

    target_diffs = np.abs((dates - ly_target_date).days).values
    target_idx = int(np.argmin(target_diffs))
    ly_target_value = float(values[target_idx])

    if target_diffs[target_idx] > 14:
        sn_forecast = hw_forecast
    else:
        last_season_year = get_season_year(last_obs_date)
        season_years = np.array([get_season_year(d) for d in dates])

        current_season_mask = season_years == last_season_year
        current_season_values = values[current_season_mask]
        current_season_count = int(np.sum(current_season_mask))

        prior_season_year = last_season_year - 1
        prior_season_mask = season_years == prior_season_year
        prior_season_values = values[prior_season_mask]
        prior_season_count = int(np.sum(prior_season_mask))

        if current_season_count >= 4 and prior_season_count >= 4:
            peak_current = float(np.max(current_season_values))
            peak_prior = float(np.max(prior_season_values))
            if peak_prior > 0:
                scale = peak_current / peak_prior
            else:
                scale = 1.0
        else:
            ly_ref_date = last_obs_date - pd.Timedelta(days=364)
            ref_diffs = np.abs((dates - ly_ref_date).days).values
            ref_idx = int(np.argmin(ref_diffs))
            ly_ref_value = float(values[ref_idx])
            if ly_ref_value > 0:
                scale = last_obs_value / ly_ref_value
            else:
                scale = 1.0

        sn_forecast = ly_target_value * scale
        sn_forecast = max(0.0, sn_forecast)

    # --- Lag-Adaptive Blend ---
    if lag_days <= 21:
        w_hw = 0.8
        w_sn = 0.2
    else:
        w_hw = 0.5
        w_sn = 0.5

    forecast = w_hw * hw_forecast + w_sn * sn_forecast
    forecast = max(0.0, forecast)

    if not np.isfinite(forecast):
        forecast = 0.0

    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(forecast)}, f)


if __name__ == "__main__":
    main()
```