

```python
"""
Multiplicative Seasonal Offset forecast for weekly Texas influenza hospital admissions.

Mechanism:
  1. Read task.json to get target_end_date. Read history.csv, sort by date.
  2. Compute target_last_year = target_end_date - 364 days (exactly 52 weeks, same day-of-week).
     Find its admissions (exact match or closest within ±7 days). Call this seasonal_target.
  3. Compute recent_last_year = last_observed_date - 364 days.
     Find its admissions (exact match or closest within ±7 days). Call this seasonal_recent.
  4. Compute target_lag_days = (target_end_date - last_observed_date).days.
  5. If target_lag_days <= 42 AND seasonal_recent is not None AND seasonal_target is not None
     AND seasonal_recent > 0:
       forecast = last_observed_value * (seasonal_target / seasonal_recent)
  6. Elif target_lag_days <= 42 AND seasonal_target is not None AND seasonal_recent is not None:
       forecast = last_observed_value + (seasonal_target - seasonal_recent)  [additive fallback]
  7. Elif seasonal_target is not None: forecast = seasonal_target (seasonal naive fallback).
  8. Else: forecast = last_observed_value.
  9. If history empty, forecast = 0.
  10. Clamp to max(0, forecast), ensure finite.

Rationale:
  The parent (additive seasonal offset, MAE 399.43) uses last_obs + (seasonal_target - seasonal_recent)
  for short-lag origins. This direction replaces the additive offset with a multiplicative ratio
  (last_obs * seasonal_target / seasonal_recent) when seasonal_recent > 0. During the growth phase
  of influenza season (autumn), admissions follow approximately proportional week-over-week changes
  rather than constant absolute changes. The multiplicative approach better captures exponential
  growth dynamics when the base level is low and accelerating. The two mechanisms diverge most when
  seasonal_recent is small relative to seasonal_target, which is typical in early autumn.

  Fallback to additive is used when seasonal_recent == 0 (division by zero), preserving the
  parent's behavior in that edge case.

Control input trace:
  target_end_date = 2024-11-23
  last_observed_date = 2024-11-09
  last_observed_value = 182
  target_lag_days = (2024-11-23 - 2024-11-09).days = 14
  target_last_year = 2024-11-23 - 364 days = 2023-11-25 → seasonal_target = 534
  recent_last_year = 2024-11-09 - 364 days = 2023-11-11 → seasonal_recent = 427
  Since 14 <= 42, seasonal_recent = 427 > 0, seasonal_target = 534:
  forecast = 182 * (534 / 427) ≈ 227.6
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
            target_lag_days <= 42
            and seasonal_recent is not None
            and seasonal_target is not None
            and seasonal_recent > 0
        ):
            # Multiplicative seasonal ratio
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