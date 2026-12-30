#!/usr/bin/env python3
"""
Seasonal Ratio Scaling for one-week-ahead forecasting of weekly Illinois
influenza hospital admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observation_date).days
- If lag_days <= 28 and len(df) >= 2 (short-lag):
  (1) For each of the last min(6, len(df)) observations, find the observation
      in history closest to (obs_date - 364 days) within ±14 days.
      Collect pairs (recent_val, seasonal_val) where seasonal_val > 0.
  (2) If at least 2 valid pairs exist and a seasonal analogue at the target
      is found: compute ratio = mean(recent_val / seasonal_val) for all valid
      pairs, then forecast = ratio * seasonal_at_target, clamped to max(0, ...).
  (3) If fewer than 2 valid pairs or no seasonal_at_target found:
      Fall back to parent's blend (0.6*trend + 0.4*seasonal, or pure trend
      if no seasonal analogue available).
- If lag_days <= 28 and len(df) == 1: use the single value.
- If lag_days > 28 (long-lag): keep parent's annual analogue logic unchanged
  (±7 day, then ±14 day, then same-month prior-year median, then overall median).
- Fallback: if empty df, forecast = 0.0.

The ratio-based approach directly encodes "this year's season is at X% of last
year's level" and scales the seasonal target accordingly, rather than averaging
a low trend with a high seasonal value. This is expected to improve MAE during
onset/decline phases where the seasonal shape is preserved but amplitude differs.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_obs(df, target_date, tolerance_days=14):
    """Find the observation in df closest to target_date within tolerance_days.
    Returns the admissions value as float, or None if no match found."""
    date_diffs = (df["date"] - target_date).abs()
    mask = date_diffs <= pd.Timedelta(days=tolerance_days)
    if mask.any():
        candidates = df[mask]
        closest_idx = (candidates["date"] - target_date).abs().idxmin()
        return float(df.loc[closest_idx, "admissions"])
    return None


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        forecast = 0.0
    else:
        last_obs_date = df.iloc[-1]["date"]
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28 and len(df) >= 2:
            # Short-lag: try seasonal ratio scaling
            n = min(6, len(df))
            recent = df.iloc[-n:].reset_index(drop=True)

            # Collect pairs (recent_val, seasonal_val) where seasonal_val > 0
            pairs = []
            for i in range(n):
                obs_date = recent.iloc[i]["date"]
                obs_val = float(recent.iloc[i]["admissions"])
                anchor = obs_date - pd.Timedelta(days=364)
                seasonal_val = find_closest_obs(df, anchor, tolerance_days=14)
                if seasonal_val is not None and seasonal_val > 0:
                    pairs.append((obs_val, seasonal_val))

            # Find seasonal analogue at target
            target_anchor = target_end_date - pd.Timedelta(days=364)
            seasonal_at_target = find_closest_obs(df, target_anchor, tolerance_days=14)

            if len(pairs) >= 2 and seasonal_at_target is not None:
                # Compute ratio = mean(recent_val / seasonal_val)
                ratios = [r / s for r, s in pairs]
                ratio = float(np.mean(ratios))
                forecast = max(0.0, ratio * seasonal_at_target)
            else:
                # Fall back to parent's blend (0.6*trend + 0.4*seasonal)
                window = df.iloc[-n:].reset_index(drop=True)
                y = window["admissions"].values.astype(float)
                first_date = window.iloc[0]["date"]
                x = np.arange(n, dtype=float)

                try:
                    coeffs = np.polyfit(x, y, 1)
                    slope, intercept = coeffs
                    x_target = (target_end_date - first_date).days / 7.0
                    trend = slope * x_target + intercept
                    trend = max(0.0, float(trend))
                except Exception:
                    trend = max(0.0, float(df.iloc[-1]["admissions"]))

                if seasonal_at_target is not None:
                    forecast = 0.6 * trend + 0.4 * seasonal_at_target
                else:
                    forecast = trend

                forecast = max(0.0, float(forecast))

        elif lag_days <= 28 and len(df) == 1:
            # Only one observation, use it
            forecast = max(0.0, float(df.iloc[-1]["admissions"]))

        else:
            # Long-lag: annual analogue logic (parent's approach)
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
                        forecast = (
                            float(df["admissions"].median()) if len(df) > 0 else 0.0
                        )

            forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
