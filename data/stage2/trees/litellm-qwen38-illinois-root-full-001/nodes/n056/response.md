

```python
#!/usr/bin/env python3
"""
Ratio-based seasonal scaling for short-lag, annual analogue for long-lag.

Mechanism:
- Compute lag_days = (target_end_date - last_observation_date).days
- If lag_days <= 28 and len(df) >= 2:
  (1) Compute trend_persistence: last 6 obs, polyfit degree 1, extrapolate
      to target_end_date, clamp >= 0; blend 0.5*trend + 0.5*last_value.
  (2) Find seasonal_ref: closest obs to target_end_date - 364 within 14 days.
  (3) For each of the last 4 observations, find its seasonal counterpart:
      closest obs to (obs_date - 364 days) within 14 days. For each pair
      where counterpart_value > 0, compute ratio_i = obs_value / counterpart_value.
  (4) If at least 1 valid ratio exists:
        intensity = median(valid_ratios), clamped to [0.2, 3.0].
        seasonal_scaled = seasonal_ref * intensity (if seasonal_ref found and > 0,
        else seasonal_scaled = trend_persistence).
        forecast = 0.6 * trend_persistence + 0.4 * seasonal_scaled.
  (5) If no valid ratios: fall back to parent's short-lag blend
        (0.7 * trend_persistence + 0.3 * seasonal_ref if seasonal_ref > 0,
        else trend_persistence).
  (6) Clamp forecast to max(0, forecast).
- If lag_days <= 28 and len(df) == 1: use the single value.
- If lag_days > 28: annual analogue logic (closest to target-364 with ±7 then
  ±14, then same-month prior-year median, then overall median).
- Fallback: if any step yields NaN or df is empty, output 0.0.

The intensity ratio adapts the seasonal reference to the current season's
relative pace, reducing over-prediction during early onset when current values
are well below last year's level at the same calendar position.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_obs(df, anchor_date, tolerance_days):
    """Find the closest observation to anchor_date within tolerance_days.
    Returns the admissions value or None if no match found."""
    date_diffs = (df["date"] - anchor_date).abs()
    mask = date_diffs <= pd.Timedelta(days=tolerance_days)
    if mask.any():
        candidates = df[mask]
        closest_idx = (candidates["date"] - anchor_date).abs().idxmin()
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
            # Short-lag: ratio-based seasonal scaling
            n = min(6, len(df))
            window = df.iloc[-n:].reset_index(drop=True)

            y = window["admissions"].values.astype(float)
            first_date = window.iloc[0]["date"]

            # x = week index (0-based from oldest in window)
            x = np.arange(n, dtype=float)

            # Fit linear regression
            coeffs = np.polyfit(x, y, 1)
            slope, intercept = coeffs

            # Extrapolate to target_end_date
            x_target = (target_end_date - first_date).days / 7.0
            trend_forecast = slope * x_target + intercept
            trend_forecast = max(0.0, float(trend_forecast))

            # Persistence
            persistence = float(df.iloc[-1]["admissions"])

            # Trend-persistence blend
            trend_persistence = 0.5 * trend_forecast + 0.5 * persistence

            # Find seasonal reference: closest observation to target_end_date - 364
            anchor = target_end_date - pd.Timedelta(days=364)
            seasonal_value = find_closest_obs(df, anchor, 14)

            # Compute intensity ratios from last 4 observations
            n_ratio = min(4, len(df))
            recent_obs = df.iloc[-n_ratio:]

            valid_ratios = []
            for _, row in recent_obs.iterrows():
                obs_date = row["date"]
                obs_value = float(row["admissions"])
                counterpart_anchor = obs_date - pd.Timedelta(days=364)
                counterpart_value = find_closest_obs(df, counterpart_anchor, 14)
                if counterpart_value is not None and counterpart_value > 0:
                    valid_ratios.append(obs_value / counterpart_value)

            if len(valid_ratios) >= 1:
                intensity = float(np.median(valid_ratios))
                intensity = max(0.2, min(3.0, intensity))

                if seasonal_value is not None and seasonal_value > 0:
                    seasonal_scaled = seasonal_value * intensity
                else:
                    seasonal_scaled = trend_persistence

                forecast = 0.6 * trend_persistence + 0.4 * seasonal_scaled
            else:
                # No valid ratios: fall back to parent's short-lag blend
                if seasonal_value is not None and seasonal_value > 0:
                    forecast = 0.7 * trend_persistence + 0.3 * seasonal_value
                else:
                    forecast = trend_persistence

            forecast = max(0.0, float(forecast))

        elif lag_days <= 28 and len(df) == 1:
            # Only one observation, use it
            forecast = max(0.0, float(df.iloc[-1]["admissions"]))

        else:
            # Long-lag: annual analogue logic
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