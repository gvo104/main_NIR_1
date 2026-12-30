

```python
#!/usr/bin/env python3
"""
Trend-Primary with Bounded Ratio Correction for one-week-ahead forecasting
of weekly Illinois influenza hospital admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observation_date).days
- If lag_days > 28 (long-lag): use annual analogue logic (±7 day, then ±14 day,
  then same-month prior-year median, then overall median).
- If lag_days <= 28 and len(df) >= 2 (short-lag):
  (a) Fit linear trend on last n=min(6, len(df)) observations.
      x_target = (target_end_date - first_window_date).days / 7
      trend = slope * x_target + intercept
  (b) For each of the last n observations, find the observation closest to
      (obs_date - 364 days) within ±14 days. Collect pairs (recent_val,
      seasonal_val) where seasonal_val > 0.
  (c) If at least 2 valid pairs: correction = clip(mean(ratios) - 1.0, -0.2, 0.2)
      forecast = max(0.0, trend * (1.0 + correction))
  (d) If fewer than 2 valid pairs: forecast = max(0.0, trend)
- If lag_days <= 28 and len(df) == 1: forecast = max(0.0, last_obs)
- Fallback: if df empty, forecast = 0.0.

The trend is the primary signal, capturing momentum during onset/decline.
The seasonal ratio serves only as a bounded multiplicative correction (±20%),
preventing the ratio from dominating when it's noisy during rapid changes.
This differs from the parent (ratio-primary) by making trend dominant.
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
            # Short-lag: trend-primary with bounded ratio correction
            n = min(6, len(df))
            window = df.iloc[-n:].reset_index(drop=True)
            y = window["admissions"].values.astype(float)
            first_date = window.iloc[0]["date"]
            x = np.arange(n, dtype=float)

            # (a) Compute linear trend
            try:
                coeffs = np.polyfit(x, y, 1)
                slope, intercept = coeffs
                x_target = (target_end_date - first_date).days / 7.0
                trend = slope * x_target + intercept
                trend = max(0.0, float(trend))
            except Exception:
                trend = max(0.0, float(df.iloc[-1]["admissions"]))

            # (b) Compute mean ratio
            pairs = []
            for i in range(n):
                obs_date = window.iloc[i]["date"]
                obs_val = float(window.iloc[i]["admissions"])
                anchor = obs_date - pd.Timedelta(days=364)
                seasonal_val = find_closest_obs(df, anchor, tolerance_days=14)
                if seasonal_val is not None and seasonal_val > 0:
                    pairs.append((obs_val, seasonal_val))

            # (c) or (d) Apply bounded correction or pure trend
            if len(pairs) >= 2:
                ratios = [r / s for r, s in pairs]
                mean_ratio = float(np.mean(ratios))
                correction = float(np.clip(mean_ratio - 1.0, -0.2, 0.2))
                forecast = max(0.0, trend * (1.0 + correction))
            else:
                forecast = max(0.0, trend)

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
```