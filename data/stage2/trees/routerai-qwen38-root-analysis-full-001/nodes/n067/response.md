```python
"""
Peak-ratio seasonal scaling for long-lag origins.

Mechanism:
- For short-lag origins (lag_days <= 28):
  Ratio-scaled seasonal reference: compute ratio = last_obs / mean(year-ago counterpart),
  then forecast = ratio * mean(target's year-ago seasonal observations).
  Fallback to persistence if no valid counterpart or target seasonal ref.

- For long-lag origins (lag_days > 28):
  1. Identify peak_recent: the most recent local maximum in admissions followed by
     at least 4 consecutive weeks of strictly decreasing values.
  2. Identify peak_prior: the most recent local maximum preceding peak_recent's date
     by at least 100 days.
  3. If both found and peak_prior > 0: season_ratio = peak_recent / peak_prior,
     clipped to [0.5, 2.0].
  4. Compute seasonal_ref: mean within ±14 days of (target_end_date - 364d),
     widen to ±28, then same-month ±1, then overall mean.
  5. forecast = seasonal_ref * season_ratio.
  Fallback: if either peak is not identifiable (history too short, no local max
  with sustained decline, no prior peak), use the unscaled seasonal reference.

Rationale: When the last observation is from the prior spring (long lag of 161-203 days),
the seasonal reference from a year ago may not reflect the current season's intensity.
If the most recent season's peak was significantly higher (or lower) than the prior
season's peak, the upcoming season is likely to follow that intensity trend. Scaling
by the peak ratio captures this inter-season drift.

Applicability: Best for long-lag origins where history spans at least two flu seasons
with clear peak-and-decline structure. For the control input (target_end_date=2024-11-16,
lag=203), peak_recent is identified at 2024-03-23 (5911) with 5 consecutive declines,
peak_prior is the 2022-23 season peak, and the forecast is seasonal_ref(≈3422) × ratio.
"""

import json
import os
import numpy as np
import pandas as pd


def _find_observations_near_date(df, target_date, primary_window=14, secondary_window=28):
    """Find admissions series near a target date, widening window if needed."""
    date_diff = (df["date"] - target_date).abs()
    mask = date_diff <= pd.Timedelta(days=primary_window)
    if mask.any():
        return df.loc[mask, "admissions"]
    mask = date_diff <= pd.Timedelta(days=secondary_window)
    if mask.any():
        return df.loc[mask, "admissions"]
    return None


def _short_lag_ratio_forecast(df, last_obs_date, last_obs_value, target_end_date):
    """Ratio-scaled seasonal reference for short-lag origins."""
    persistence = last_obs_value
    seasonal_counterpart_date = last_obs_date - pd.Timedelta(days=364)
    counterpart_obs = _find_observations_near_date(
        df, seasonal_counterpart_date, primary_window=14, secondary_window=28
    )
    if counterpart_obs is None or len(counterpart_obs) == 0:
        return persistence
    counterpart_mean = float(counterpart_obs.mean())
    if counterpart_mean <= 0 or not np.isfinite(counterpart_mean):
        return persistence
    ratio = last_obs_value / counterpart_mean
    target_seasonal_date = target_end_date - pd.Timedelta(days=364)
    target_seasonal_obs = _find_observations_near_date(
        df, target_seasonal_date, primary_window=14, secondary_window=28
    )
    if target_seasonal_obs is None or len(target_seasonal_obs) == 0:
        return persistence
    target_seasonal_ref = float(target_seasonal_obs.mean())
    if not np.isfinite(target_seasonal_ref) or target_seasonal_ref < 0:
        return persistence
    forecast = ratio * target_seasonal_ref
    if not np.isfinite(forecast) or forecast < 0:
        return persistence
    return forecast


def _long_lag_seasonal_forecast(df, target_end_date):
    """Smoothed seasonal reference for long-lag origins (parent logic)."""
    seasonal_date = target_end_date - pd.Timedelta(days=364)
    date_diff = (df["date"] - seasonal_date).abs()
    within_14 = date_diff <= pd.Timedelta(days=14)
    if within_14.any():
        return float(df.loc[within_14, "admissions"].mean())
    within_28 = date_diff <= pd.Timedelta(days=28)
    if within_28.any():
        return float(df.loc[within_28, "admissions"].mean())
    target_month = target_end_date.month
    valid_months = set()
    for dm in [-1, 0, 1]:
        m = (target_month - 1 + dm) % 12 + 1
        valid_months.add(m)
    month_mask = df["date"].dt.month.isin(valid_months)
    if month_mask.any():
        return float(df.loc[month_mask, "admissions"].mean())
    return float(df["admissions"].mean())


def _find_local_maxima(admissions):
    """Find indices of all local maxima (strictly greater than both neighbors)."""
    n = len(admissions)
    indices = []
    for i in range(n):
        is_max = True
        if i > 0 and admissions[i] <= admissions[i - 1]:
            is_max = False
        if i < n - 1 and admissions[i] <= admissions[i + 1]:
            is_max = False
        if is_max:
            indices.append(i)
    return indices


def _has_sustained_decline(admissions, peak_idx, min_declines=4):
    """Check if at least min_declines consecutive strict decreases follow peak_idx."""
    n = len(admissions)
    if peak_idx + min_declines >= n:
        return False
    for k in range(1, min_declines + 1):
        if admissions[peak_idx + k] >= admissions[peak_idx + k - 1]:
            return False
    return True


def _long_lag_peak_ratio_forecast(df, target_end_date):
    """Peak-ratio seasonal scaling for long-lag origins."""
    # Compute base seasonal reference (parent logic)
    seasonal_ref = _long_lag_seasonal_forecast(df, target_end_date)

    admissions = df["admissions"].values.astype(float)
    dates = df["date"].values
    n = len(admissions)

    if n < 10:
        return seasonal_ref

    # Find all local maxima
    local_max_indices = _find_local_maxima(admissions)
    if not local_max_indices:
        return seasonal_ref

    # Find peak_recent: most recent local max with sustained decline (>=4 consecutive decreases)
    peak_recent_idx = None
    for i in reversed(local_max_indices):
        if _has_sustained_decline(admissions, i, min_declines=4):
            peak_recent_idx = i
            break

    if peak_recent_idx is None:
        return seasonal_ref

    peak_recent_date = pd.Timestamp(dates[peak_recent_idx])
    peak_recent_value = admissions[peak_recent_idx]

    # Find peak_prior: most recent local max preceding peak_recent by at least 100 days
    cutoff = peak_recent_date - pd.Timedelta(days=100)
    peak_prior_idx = None
    for i in reversed(local_max_indices):
        if pd.Timestamp(dates[i]) < cutoff:
            peak_prior_idx = i
            break

    if peak_prior_idx is None:
        return seasonal_ref

    peak_prior_value = admissions[peak_prior_idx]
    if peak_prior_value <= 0 or not np.isfinite(peak_prior_value):
        return seasonal_ref

    season_ratio = peak_recent_value / peak_prior_value
    season_ratio = float(np.clip(season_ratio, 0.5, 2.0))

    forecast = seasonal_ref * season_ratio
    if not np.isfinite(forecast) or forecast < 0:
        return seasonal_ref

    return forecast


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        last_obs_value = float(df["admissions"].iloc[-1])
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28:
            prediction = _short_lag_ratio_forecast(
                df, last_obs_date, last_obs_value, target_end_date
            )
        else:
            prediction = _long_lag_peak_ratio_forecast(df, target_end_date)

    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```