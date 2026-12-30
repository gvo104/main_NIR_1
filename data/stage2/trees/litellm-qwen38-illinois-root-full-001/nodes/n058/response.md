

```python
#!/usr/bin/env python3
"""
Exponential-Weight Ratio + Trend Blend for one-week-ahead forecasting of
weekly Illinois influenza hospital admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observation_date).days
- If lag_days > 28 (long-lag): use annual analogue logic (±7 day, ±14 day,
  same-month prior-year median, overall median).
- If lag_days <= 28 and len(df) >= 2 (short-lag):
  (a) For each of the last n=min(6,len(df)) observations, find the closest
      observation to (obs_date - 364d) within ±14d. If found and > 0,
      record the ratio (recent_val / seasonal_val) along with its original
      position index i in the window.
  (b) Apply exponential weights w_i = 0.7^(n-1-i) where i is the original
      position (0 = oldest of the n). Compute weighted_ratio =
      sum(w_i * r_i) / sum(w_i) over valid pairs only.
  (c) Fit a linear trend (slope, intercept) to the last n observations
      with x = 0..n-1. Compute x_target = (target_end_date - first_window_date).days / 7.
      trend = max(0, slope * x_target + intercept).
  (d) Find seasonal_at_target: closest obs to (target_end_date - 364d) within ±14d.
  (e) If len(valid_pairs) >= 2 and seasonal_at_target is not None:
      forecast = 0.5 * trend + 0.5 * max(0, weighted_ratio * seasonal_at_target)
  (f) Else: forecast = trend.
- If lag_days <= 28 and len(df) == 1: use the single value.
- Clamp forecast to max(0.0, forecast).
- Fallback: if df empty, forecast = 0.0.

Deviation from parent: The parent uses equal-weight mean of ratios and
discards the trend entirely in the main branch. This implementation applies
exponential weighting (decay factor 0.7) so that recent ratios are more
influential, and blends 50/50 with the linear trend to capture momentum
during onset/decline phases.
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
            # Short-lag: exponential-weight ratio + trend blend
            n = min(6, len(df))
            recent = df.iloc[-n:].reset_index(drop=True)

            # (a) Collect ratios with their original position index
            ratios_with_idx = []  # list of (original_index, ratio_value)
            for i in range(n):
                obs_date = recent.iloc[i]["date"]
                obs_val = float(recent.iloc[i]["admissions"])
                anchor = obs_date - pd.Timedelta(days=364)
                seasonal_val = find_closest_obs(df, anchor, tolerance_days=14)
                if seasonal_val is not None and seasonal_val > 0:
                    ratios_with_idx.append((i, obs_val / seasonal_val))

            # (c) Compute linear trend
            window = df.iloc[-n:].reset_index(drop=True)
            y = window["admissions"].values.astype(float)
            first_date = window.iloc[0]["date"]
            x = np.arange(n, dtype=float)

            try:
                coeffs = np.polyfit(x, y, 1)
                slope, intercept = coeffs
                x_target = (target_end_date - first_date).days / 7.0
                trend = max(0.0, float(slope * x_target + intercept))
            except Exception:
                trend = max(0.0, float(df.iloc[-1]["admissions"]))

            # (d) Find seasonal analogue at target
            target_anchor = target_end_date - pd.Timedelta(days=364)
            seasonal_at_target = find_closest_obs(df, target_anchor, tolerance_days=14)

            # (e)/(f) Combine
            if len(ratios_with_idx) >= 2 and seasonal_at_target is not None:
                # (b) Apply exponential weights based on original position
                weights = np.array([0.7 ** (n - 1 - idx) for idx, _ in ratios_with_idx])
                ratio_vals = np.array([r for _, r in ratios_with_idx])
                weighted_ratio = float(np.sum(weights * ratio_vals) / np.sum(weights))
                ratio_component = max(0.0, weighted_ratio * seasonal_at_target)
                forecast = 0.5 * trend + 0.5 * ratio_component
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
                        forecast = float(df["admissions"].median())

            forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```