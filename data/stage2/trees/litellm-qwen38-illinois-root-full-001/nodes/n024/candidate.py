#!/usr/bin/env python3
"""
Shrink short-lag seasonal ratio toward persistence for weekly Illinois influenza hospital admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 28 (short-lag branch):
  - persistence = last observed admissions
  - seasonal_target: observation closest to (target_end_date - 364 days) within ±14 days
  - seasonal_last: observation closest to (last_observed_date - 364 days) within ±14 days
  - Tie-break: earlier date wins.
  - If either is missing or seasonal_last == 0, forecast = persistence.
  - Otherwise:
    ratio = seasonal_target / seasonal_last
    dist_t = abs(seasonal_target_date - anchor_target) in days
    dist_l = abs(seasonal_last_date - anchor_last) in days
    proximity = max(0.01, 1 - min(dist_t, dist_l) / 14)
    trust = seasonal_last / (seasonal_last + 50) * proximity
    multiplier = 1 + trust * (ratio - 1)
    forecast = persistence * multiplier
  - The shrinkage toward 1 (i.e., toward persistence) reduces overconfidence
    when the prior-year denominator is small.
- If lag_days > 28 (long-lag branch): annual analogue logic with fallbacks.

Clamp to max(0, forecast). If history is empty, forecast = 0.0.
"""

import json
import os
import pandas as pd


def find_closest(df, anchor, window_days=14):
    """Find the observation closest to anchor within window_days.
    Returns (value, date) or (None, None) if no match.
    Tie-break: earlier date wins.
    """
    date_diffs = (df["date"] - anchor).abs()
    mask = date_diffs <= pd.Timedelta(days=window_days)
    if not mask.any():
        return None, None
    candidates = df[mask]
    # Use idxmin on absolute difference; for ties, idxmin returns the first (earliest date)
    # since df is sorted by date
    closest_idx = (candidates["date"] - anchor).abs().idxmin()
    return float(df.loc[closest_idx, "admissions"]), df.loc[closest_idx, "date"]


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback: empty history
    if len(df) == 0:
        forecast = 0.0
    else:
        last_observed_date = df["date"].iloc[-1]
        last_value = float(df["admissions"].iloc[-1])
        lag_days = (target_end_date - last_observed_date).days

        if lag_days <= 28:
            # Short-lag branch: shrunk seasonal ratio adjustment
            persistence = last_value

            anchor_target = target_end_date - pd.Timedelta(days=364)
            anchor_last = last_observed_date - pd.Timedelta(days=364)

            seasonal_target, target_date = find_closest(
                df, anchor_target, window_days=14
            )
            seasonal_last, last_date = find_closest(df, anchor_last, window_days=14)

            if seasonal_target is None or seasonal_last is None or seasonal_last == 0:
                forecast = persistence
            else:
                ratio = seasonal_target / seasonal_last
                dist_t = abs((target_date - anchor_target).days)
                dist_l = abs((last_date - anchor_last).days)
                proximity = max(0.01, 1.0 - min(dist_t, dist_l) / 14.0)
                trust = (seasonal_last / (seasonal_last + 50.0)) * proximity
                multiplier = 1.0 + trust * (ratio - 1.0)
                forecast = persistence * multiplier
        else:
            # Long-lag branch: annual analogue logic
            anchor = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - anchor).abs()

            forecast = None

            # Try ±7 days first
            mask_7 = date_diffs <= pd.Timedelta(days=7)
            if mask_7.any():
                candidates = df[mask_7]
                closest_idx = (candidates["date"] - anchor).abs().idxmin()
                forecast = float(df.loc[closest_idx, "admissions"])
            else:
                # Try ±14 days
                mask_14 = date_diffs <= pd.Timedelta(days=14)
                if mask_14.any():
                    candidates = df[mask_14]
                    closest_idx = (candidates["date"] - anchor).abs().idxmin()
                    forecast = float(df.loc[closest_idx, "admissions"])
                else:
                    # Fallback: median of observations in the same month of the prior year
                    target_month = target_end_date.month
                    prior_year = target_end_date.year - 1

                    month_mask = (df["date"].dt.month == target_month) & (
                        df["date"].dt.year == prior_year
                    )
                    if month_mask.any():
                        forecast = float(df.loc[month_mask, "admissions"].median())
                    else:
                        # Last resort: overall median
                        forecast = float(df["admissions"].median())

    # Clamp to nonnegative
    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
