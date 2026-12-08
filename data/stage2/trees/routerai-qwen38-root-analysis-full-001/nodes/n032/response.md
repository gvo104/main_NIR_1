```python
"""
Ratio-scaled seasonal reference for short-lag origins.

Mechanism:
- For short-lag origins (lag_days <= 28):
  1. Compute seasonal_counterpart_date = last_obs_date - 364 days.
  2. Find observations within ±14 days of seasonal_counterpart_date (widen to ±28 if needed).
  3. Compute ratio = last_obs / mean(counterpart_observations).
  4. Compute target_seasonal_date = target_end_date - 364 days.
  5. Find observations within ±14 days of target_seasonal_date (widen to ±28 if needed).
  6. forecast = ratio * mean(target_seasonal_observations).
  Fallback: if no counterpart found or its mean is zero/non-finite, use persistence.
           if no target seasonal ref found, use persistence.
- For long-lag origins (lag_days > 28):
  Retain parent's smoothed seasonal reference logic (mean within ±14 days of
  52-week-prior target date, with fallback hierarchy: ±28 days, same month ±1,
  overall mean).

Rationale: The ratio of the last observation to its year-ago counterpart captures
the year-over-year intensity shift. Scaling the target's seasonal reference by
this ratio accounts for the ongoing trajectory (e.g., rising toward peak) while
anchoring to the seasonal pattern. This is most impactful when the flu is in an
active phase and pure persistence under- or over-predicts relative to the seasonal
level.

Applicability: Best when the seasonal pattern is stable year-over-year and the
current season's intensity differs from last year's by a consistent multiplicative
factor.
"""

import json
import os
import numpy as np
import pandas as pd


def _find_observations_near_date(df, target_date, primary_window=14, secondary_window=28):
    """Find admissions series near a target date, widening window if needed."""
    date_diff = (df["date"] - target_date).abs()

    # Primary window
    mask = date_diff <= pd.Timedelta(days=primary_window)
    if mask.any():
        return df.loc[mask, "admissions"]

    # Secondary (widened) window
    mask = date_diff <= pd.Timedelta(days=secondary_window)
    if mask.any():
        return df.loc[mask, "admissions"]

    return None


def _short_lag_ratio_forecast(df, last_obs_date, last_obs_value, target_end_date):
    """Ratio-scaled seasonal reference for short-lag origins."""
    persistence = last_obs_value

    # Step 1: Find seasonal counterpart of last observation (last_obs_date - 364d)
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

    # Step 2: Find target seasonal reference (target_end_date - 364d)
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
    """Smoothed seasonal reference for long-lag origins (parent logic unchanged)."""
    seasonal_date = target_end_date - pd.Timedelta(days=364)
    date_diff = (df["date"] - seasonal_date).abs()

    # Step 1: Mean within ±14 days
    within_14 = date_diff <= pd.Timedelta(days=14)
    if within_14.any():
        return float(df.loc[within_14, "admissions"].mean())

    # Step 2: Mean within ±28 days
    within_28 = date_diff <= pd.Timedelta(days=28)
    if within_28.any():
        return float(df.loc[within_28, "admissions"].mean())

    # Step 3: Mean of same month ± 1 month (any year)
    target_month = target_end_date.month
    valid_months = set()
    for dm in [-1, 0, 1]:
        m = (target_month - 1 + dm) % 12 + 1
        valid_months.add(m)

    month_mask = df["date"].dt.month.isin(valid_months)
    if month_mask.any():
        return float(df.loc[month_mask, "admissions"].mean())

    # Step 4: Overall mean
    return float(df["admissions"].mean())


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Handle empty history
    if df.empty:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        last_obs_value = float(df["admissions"].iloc[-1])
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28:
            # Short-lag: ratio-scaled seasonal reference
            prediction = _short_lag_ratio_forecast(
                df, last_obs_date, last_obs_value, target_end_date
            )
        else:
            # Long-lag: smoothed seasonal reference (parent logic)
            prediction = _long_lag_seasonal_forecast(df, target_end_date)

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```