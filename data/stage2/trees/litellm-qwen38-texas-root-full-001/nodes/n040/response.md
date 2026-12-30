

```python
"""
Season-ratio scaled seasonal naive for weekly Texas influenza hospital admissions.

Mechanism:
  1. Read task.json for target_end_date; read history.csv, sort by date.
  2. Compute target_last_year = target_end_date - 364 days (exactly 52 weeks).
     Find seasonal_target via exact or ±7-day match in history.
  3. Compute recent_last_year = last_observed_date - 364 days.
     Find seasonal_recent via exact or ±7-day match in history.
  4. Compute target_lag_days = (target_end_date - last_observed_date).days.
  5. If target_lag_days <= 42 AND seasonal_recent is not None AND seasonal_target is not None:
       forecast = last_obs + (seasonal_target - seasonal_recent)  [additive offset]
  6. Elif target_lag_days > 42 AND seasonal_target is not None AND seasonal_recent is not None
     AND seasonal_recent > 0:
       ratio = last_obs / seasonal_recent, clamped to [0.2, 5.0]
       forecast = seasonal_target * ratio  [ratio-scaled seasonal naive]
  7. Elif seasonal_target is not None: forecast = seasonal_target.
  8. Else: forecast = last_obs.
  9. If history empty, forecast = 0.
  10. Clamp to max(0, forecast), ensure finite.

Rationale:
  The parent (additive seasonal offset, MAE 399.43) uses additive offset for short
  lags (≤42 days) and pure seasonal naive for long lags (>42 days). For long-lag
  origins (7 of 35), the last observed value may indicate a different seasonal level
  than last year. The ratio scaling captures this: if the current season is running
  higher (or lower) than last year at the same calendar point, we scale the seasonal
  target accordingly. The ratio is clamped to [0.2, 5.0] to prevent extreme scaling
  when seasonal_recent is very small.

Control input trace:
  target_end_date = 2024-11-16
  last_observed_date = 2024-04-27, last_observed_value = 150
  target_lag_days = (2024-11-16 - 2024-04-27).days = 203
  target_last_year = 2024-11-16 - 364 days = 2023-11-18 → seasonal_target = 373
  recent_last_year = 2024-04-27 - 364 days = 2023-04-29 → seasonal_recent = 110
  Since 203 > 42 and seasonal_recent = 110 > 0:
    ratio = 150 / 110 ≈ 1.3636 (within [0.2, 5.0])
    forecast = 373 * 1.3636 ≈ 508.6
"""

import json
import math
import os

import pandas as pd


def find_closest_value(df, target_date, max_days=7):
    """Find the admissions value for target_date (exact match or closest within ±max_days).

    Returns None if no row is within the tolerance.
    """
    # Exact match
    mask_exact = df["date"] == target_date
    if mask_exact.any():
        return float(df.loc[mask_exact, "admissions"].iloc[0])

    # Closest within ±max_days
    diff = (df["date"] - target_date).abs()
    mask_close = diff <= pd.Timedelta(days=max_days)
    if mask_close.any():
        idx_close = diff[mask_close].idxmin()
        return float(df.loc[idx_close, "admissions"])

    return None


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_observed_date = df.iloc[-1]["date"]
        last_observed_value = float(df.iloc[-1]["admissions"])

        # Step 2: Compute target_last_year = target_end_date - 364 days
        target_last_year = target_end_date - pd.Timedelta(days=364)
        seasonal_target = find_closest_value(df, target_last_year)

        # Step 3: Compute recent_last_year = last_observed_date - 364 days
        recent_last_year = last_observed_date - pd.Timedelta(days=364)
        seasonal_recent = find_closest_value(df, recent_last_year)

        # Step 4: Compute target_lag_days
        target_lag_days = (target_end_date - last_observed_date).days

        # Steps 5-8: Main logic
        if (
            target_lag_days <= 42
            and seasonal_recent is not None
            and seasonal_target is not None
        ):
            # Additive seasonal offset: adjust last observed by last year's seasonal change
            prediction = last_observed_value + (seasonal_target - seasonal_recent)
        elif (
            target_lag_days > 42
            and seasonal_target is not None
            and seasonal_recent is not None
            and seasonal_recent > 0
        ):
            # Ratio-scaled seasonal naive for long lags
            ratio = last_observed_value / seasonal_recent
            ratio = max(0.2, min(5.0, ratio))
            prediction = seasonal_target * ratio
        elif seasonal_target is not None:
            # Seasonal naive fallback
            prediction = seasonal_target
        else:
            # Last resort: use last observed value
            prediction = last_observed_value

    # Safety: ensure finite and nonnegative
    if not math.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```