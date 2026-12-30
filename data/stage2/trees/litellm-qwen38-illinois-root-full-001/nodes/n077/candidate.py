"""
Long-lag robust season-ratio seasonal template for weekly Illinois influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json. Parse target_end_date. Sort, deduplicate, keep rows on or before issue_date.
  2. Compute HW forecast:
     - Resample to weekly Saturday frequency, fill gaps with linear interpolation + ffill.
     - If >= 105 obs: ExponentialSmoothing(trend='add', seasonal='add', seasonal_periods=52).
     - If < 105 obs: ExponentialSmoothing(trend='add', damped_trend=True).
     - steps = max(1, lag_days//7) if lag_days > 0 else 0; if steps=0, hw=last_obs.
  3. Compute Seasonal Naive (SN) with robust season-intensity ratio:
     - ly_target = nearest observation to (target_end_date - 364d). If distance > 14d, sn = hw.
     - Identify current season (Oct-Apr window containing last_obs_date) and prior season.
     - For both seasons require at least 4 observations.
     - peak = max, total = sum for each season.
     - If both counts >= 4 and peak_prior > 0 and total_prior > 0:
       ratio_peak = peak_current / peak_prior
       ratio_total = total_current / total_prior
       geo = sqrt(ratio_peak * ratio_total)
       robust_scale = 0.65 * 1.0 + 0.35 * clip(geo, 0.5, 2.0)
     - Else robust_scale = 1.0.
     - sn = max(0, ly_target * robust_scale).
  4. Lag-adaptive blend:
     - lag_days <= 21: w_hw=0.8, w_sn=0.2
     - 21 < lag_days <= 100: w_hw=0.5, w_sn=0.5
     - lag_days > 100: w_hw=0.2, w_sn=0.8
  5. forecast = w_hw*hw + w_sn*sn, clamped to >= 0, replaced with last_obs if nonfinite.

Applicability:
  - Short-lag origins (in-season, ~14 day lag): HW dominates since recent in-season data is informative.
  - Medium-lag origins (22-100 days): Equal blend.
  - Long-lag origins (>100 days, 23-29 week extrapolation): SN-heavy blend (0.8 weight) since
    the previous season's observed week is more reliable than HW's long-range damped-trend
    extrapolation. The robust scale uses both peak and total ratios with geometric mean and
    shrinkage toward 1.0, making it less sensitive to a single extreme observation than the
    parent's peak-only ratio.

Deviation from planner:
  - None material. Implementation follows the planner's instructions exactly.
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
    if date.month >= 10:  # Oct, Nov, Dec
        return date.year
    elif date.month <= 4:  # Jan, Feb, Mar, Apr
        return date.year - 1
    else:  # May-Sep (inter-season, assign to prior season)
        return date.year - 1


def main():
    # Read inputs
    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = pd.Timestamp(task["issue_date"])

    # Ensure output directory exists
    os.makedirs("./working", exist_ok=True)

    # Sort by date, remove duplicates (keep last), keep rows on or before issue_date
    history = (
        history[history["date"] <= issue_date]
        .sort_values("date")
        .drop_duplicates(subset="date", keep="last")
        .reset_index(drop=True)
    )

    # Fallback: fewer than 20 rows uses mean of last min(4, n)
    if len(history) < 20:
        n = min(4, len(history))
        forecast = float(history["admissions"].tail(n).mean())
        forecast = max(0.0, forecast)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": float(forecast)}, f)
        return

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

    lag_days = (target_end_date - last_date).days
    steps = max(1, lag_days // 7) if lag_days > 0 else 0

    if steps == 0:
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

    # --- Seasonal Naive Forecast with Robust Season-Intensity Ratio ---
    ly_target_date = target_end_date - pd.Timedelta(days=364)

    dates = pd.DatetimeIndex(history["date"].values)
    values = history["admissions"].values.astype(float)

    # Find nearest observation to ly_target_date
    target_diffs = np.abs((dates - ly_target_date).days).values
    target_idx = int(np.argmin(target_diffs))
    ly_target_value = float(values[target_idx])

    if target_diffs[target_idx] > 14:
        sn_forecast = hw_forecast
    else:
        # Determine the season of the last observation
        last_season_year = get_season_year(last_obs_date)

        # Assign each observation to its flu season
        season_years = np.array([get_season_year(d) for d in dates])

        # Current season (contains last observation)
        current_season_mask = season_years == last_season_year
        current_season_values = values[current_season_mask]
        current_season_count = int(np.sum(current_season_mask))

        # Prior season
        prior_season_year = last_season_year - 1
        prior_season_mask = season_years == prior_season_year
        prior_season_values = values[prior_season_mask]
        prior_season_count = int(np.sum(prior_season_mask))

        # Robust season-intensity ratio
        if (
            current_season_count >= 4
            and prior_season_count >= 4
            and float(np.max(prior_season_values)) > 0
            and float(np.sum(prior_season_values)) > 0
        ):
            peak_current = float(np.max(current_season_values))
            peak_prior = float(np.max(prior_season_values))
            total_current = float(np.sum(current_season_values))
            total_prior = float(np.sum(prior_season_values))

            ratio_peak = peak_current / peak_prior
            ratio_total = total_current / total_prior
            geo = np.sqrt(ratio_peak * ratio_total)
            robust_scale = 0.65 * 1.0 + 0.35 * float(np.clip(geo, 0.5, 2.0))
        else:
            robust_scale = 1.0

        sn_forecast = ly_target_value * robust_scale
        sn_forecast = max(0.0, sn_forecast)

    # --- Lag-Adaptive Blend ---
    if lag_days <= 21:
        w_hw = 0.8
        w_sn = 0.2
    elif lag_days <= 100:
        w_hw = 0.5
        w_sn = 0.5
    else:
        w_hw = 0.2
        w_sn = 0.8

    forecast = w_hw * hw_forecast + w_sn * sn_forecast
    forecast = max(0.0, forecast)

    # Replace with last_obs if nonfinite
    if not np.isfinite(forecast):
        forecast = last_obs_value

    # Write output
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(forecast)}, f)


if __name__ == "__main__":
    main()
