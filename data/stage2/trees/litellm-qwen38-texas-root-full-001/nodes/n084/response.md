

```python
"""
Damped YoY Ratio for Long-Lag Origins: weekly Texas influenza hospital admissions forecast.

Mechanism:
  1. Read task.json to get target_end_date. Read history.csv, sort by date.
  2. Compute last_observed_date, last_observed_value from the last row.
  3. Compute target_lag_days = (target_end_date - last_observed_date).days.
  4. Compute target_last_year = target_end_date - 364 days; find seasonal_target (exact or ±7-day match).
  5. Compute recent_last_year = last_observed_date - 364 days; find seasonal_recent (exact or ±7-day match).
  6. If target_lag_days > 42 AND seasonal_target is not None AND seasonal_recent is not None AND seasonal_recent > 0:
       ratio = last_observed_value / seasonal_recent
       damping = 42.0 / target_lag_days, clamped to [0.1, 1.0]
       forecast = seasonal_target * (ratio ** damping)
  7. Elif target_lag_days > 42 AND seasonal_target is not None:
       forecast = seasonal_target (pure seasonal naive)
  8. Elif target_lag_days <= 42 AND seasonal_recent is not None AND seasonal_target is not None AND seasonal_recent > 0:
       forecast = last_observed_value * (seasonal_target / seasonal_recent)  [multiplicative seasonal offset]
  9. Elif target_lag_days <= 42 AND seasonal_target is not None AND seasonal_recent is not None:
       forecast = last_observed_value + (seasonal_target - seasonal_recent)  [additive fallback]
  10. Elif seasonal_target is not None: forecast = seasonal_target
  11. Else: forecast = last_observed_value
  12. If history empty, forecast = 0. Clamp to max(0, forecast), ensure finite.

Rationale:
  For long-lag origins (161-203 days), the parent falls back to pure seasonal naive, discarding
  the information that the current season's level relative to last year at the same calendar point
  carries predictive information. The damped multiplicative ratio captures whether the current
  season is running above or below last year's pace, while the damping factor (42/lag_days)
  reduces over-extrapolation risk over 200+ days. For short-lag origins (<=42 days), the
  parent's multiplicative seasonal offset logic is preserved unchanged.

Control input trace:
  target_end_date = 2024-11-16
  last_observed_date = 2024-04-27
  last_observed_value = 150
  target_lag_days = (2024-11-16 - 2024-04-27).days = 203
  target_last_year = 2024-11-16 - 364 days = 2023-11-18 → seasonal_target = 373
  recent_last_year = 2024-04-27 - 364 days = 2023-04-29 → seasonal_recent = 110
  Since 203 > 42, seasonal_target = 373 (not None), seasonal_recent = 110 (> 0):
  ratio = 150 / 110 ≈ 1.3636
  damping = 42.0 / 203 ≈ 0.2069 (within [0.1, 1.0])
  forecast = 373 * (1.3636 ** 0.2069) ≈ 373 * 1.0663 ≈ 397.7
  This exceeds 373 (seasonal naive) as expected, confirming the current season is tracking higher.
"""

import json
import math
import os

import pandas as pd


def find_closest_value(df, target_date, max_days=7):
    """Find the admissions value for target_date (exact match or closest within ±max_days).

    Returns None if no row is within the tolerance.
    """
    mask_exact = df["date"] == target_date
    if mask_exact.any():
        return float(df.loc[mask_exact, "admissions"].iloc[0])

    diff = (df["date"] - target_date).abs()
    mask_close = diff <= pd.Timedelta(days=max_days)
    if mask_close.any():
        idx_close = diff[mask_close].idxmin()
        return float(df.loc[idx_close, "admissions"])

    return None


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_observed_date = df.iloc[-1]["date"]
        last_observed_value = float(df.iloc[-1]["admissions"])

        target_last_year = target_end_date - pd.Timedelta(days=364)
        seasonal_target = find_closest_value(df, target_last_year)

        recent_last_year = last_observed_date - pd.Timedelta(days=364)
        seasonal_recent = find_closest_value(df, recent_last_year)

        target_lag_days = (target_end_date - last_observed_date).days

        if (
            target_lag_days > 42
            and seasonal_target is not None
            and seasonal_recent is not None
            and seasonal_recent > 0
        ):
            # Damped YoY ratio for long-lag origins
            ratio = last_observed_value / seasonal_recent
            damping = 42.0 / target_lag_days
            damping = max(0.1, min(1.0, damping))
            prediction = seasonal_target * (ratio ** damping)
        elif target_lag_days > 42 and seasonal_target is not None:
            # Pure seasonal naive for long-lag origins
            prediction = seasonal_target
        elif (
            target_lag_days <= 42
            and seasonal_recent is not None
            and seasonal_target is not None
            and seasonal_recent > 0
        ):
            # Multiplicative seasonal offset (parent logic for short-lag)
            prediction = last_observed_value * (seasonal_target / seasonal_recent)
        elif (
            target_lag_days <= 42
            and seasonal_target is not None
            and seasonal_recent is not None
        ):
            # Additive fallback (seasonal_recent == 0, cannot divide)
            prediction = last_observed_value + (seasonal_target - seasonal_recent)
        elif seasonal_target is not None:
            # Seasonal naive fallback
            prediction = seasonal_target
        else:
            # Last resort
            prediction = last_observed_value

    if not math.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```