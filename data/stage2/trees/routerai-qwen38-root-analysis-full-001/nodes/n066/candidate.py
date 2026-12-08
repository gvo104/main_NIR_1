"""
Multi-point weighted ratio-scaled seasonal reference for short-lag origins.

Mechanism:
- For short-lag origins (lag_days <= 28):
  1. Take the last K=min(5, len(df)) observations (oldest to newest).
  2. For each, compute counterpart_date = obs_date - 364 days. Find admissions
     within ±14 days (widen to ±28 if empty). If found and mean > 0, compute
     ratio_i = obs_value / counterpart_mean.
  3. Assign exponential weights w_i = 0.5^((K-1-i)/2) where i=0 is oldest.
     If fewer than 2 valid ratios, fall back to single-point ratio (last obs only).
     If zero valid ratios, use persistence.
  4. weighted_ratio = sum(w_i * ratio_i) / sum(w_i).
  5. target_seasonal_date = target_end_date - 364 days. Find observations within
     ±14 days (widen to ±28). target_seasonal_ref = their mean.
  6. forecast = weighted_ratio * target_seasonal_ref. If not finite or negative,
     use persistence.
- For long-lag origins (lag_days > 28):
  Retain parent's smoothed seasonal reference logic unchanged (±14d mean, ±28d,
  same-month±1, overall mean).

Rationale: A single last-observation ratio is a noisy estimate of the YoY
intensity factor. Averaging ratios from the last 5 observations with exponential
weighting (half-life 2 weeks) reduces variance in the ratio estimate, yielding
a more stable forecast on short-lag origins where the parent's single-point
ratio can overshoot or undershoot due to weekly noise.

Applicability: Best when the seasonal pattern is stable year-over-year and the
current season's intensity differs from last year's by a consistent multiplicative
factor that can be estimated from multiple recent observations.
"""

import json
import os
import numpy as np
import pandas as pd


def _find_observations_near_date(
    df, target_date, primary_window=14, secondary_window=28
):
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


def _short_lag_single_ratio_forecast(
    df, last_obs_date, last_obs_value, target_end_date
):
    """Parent's single-point ratio-scaled seasonal reference (fallback)."""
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


def _short_lag_weighted_ratio_forecast(
    df, last_obs_date, last_obs_value, target_end_date
):
    """Multi-point weighted ratio-scaled seasonal reference for short-lag origins."""
    persistence = last_obs_value
    K = min(5, len(df))

    # Get last K observations (oldest to newest)
    last_k = df.iloc[-K:]

    valid_ratios = []
    valid_weights = []

    for i in range(K):
        obs_date = last_k["date"].iloc[i]
        obs_value = float(last_k["admissions"].iloc[i])

        # Compute counterpart date (364 days prior)
        counterpart_date = obs_date - pd.Timedelta(days=364)

        # Find observations near counterpart date
        counterpart_obs = _find_observations_near_date(
            df, counterpart_date, primary_window=14, secondary_window=28
        )

        if counterpart_obs is not None and len(counterpart_obs) > 0:
            counterpart_mean = float(counterpart_obs.mean())
            if counterpart_mean > 0 and np.isfinite(counterpart_mean):
                ratio = obs_value / counterpart_mean
                # Exponential weight with half-life 2 weeks: w_i = 0.5^((K-1-i)/2)
                weight = 0.5 ** ((K - 1 - i) / 2.0)
                valid_ratios.append(ratio)
                valid_weights.append(weight)

    # Zero valid ratios: use persistence
    if len(valid_ratios) == 0:
        return persistence

    # Fewer than 2 valid ratios: fall back to parent's single-point ratio
    if len(valid_ratios) < 2:
        return _short_lag_single_ratio_forecast(
            df, last_obs_date, last_obs_value, target_end_date
        )

    # Compute weighted ratio
    weighted_ratio = sum(w * r for w, r in zip(valid_weights, valid_ratios)) / sum(
        valid_weights
    )

    # Find target seasonal reference
    target_seasonal_date = target_end_date - pd.Timedelta(days=364)
    target_seasonal_obs = _find_observations_near_date(
        df, target_seasonal_date, primary_window=14, secondary_window=28
    )

    if target_seasonal_obs is None or len(target_seasonal_obs) == 0:
        return persistence

    target_seasonal_ref = float(target_seasonal_obs.mean())
    if not np.isfinite(target_seasonal_ref) or target_seasonal_ref < 0:
        return persistence

    forecast = weighted_ratio * target_seasonal_ref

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
            # Short-lag: multi-point weighted ratio-scaled seasonal reference
            prediction = _short_lag_weighted_ratio_forecast(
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
