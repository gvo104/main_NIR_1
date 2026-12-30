

```python
"""
Additive seasonal offset for all lags - weekly Texas influenza hospital admissions.

Mechanism:
  1. Read task.json for target_end_date; read history.csv, sort by date.
  2. If history is empty, predict 0.
  3. Compute target_last_year = target_end_date - 364 days (exactly 52 weeks).
     Find seasonal_target via exact or ±7-day match in history.
  4. Compute recent_last_year = last_observed_date - 364 days.
     Find seasonal_recent via exact or ±7-day match in history.
  5. If both seasonal_target and seasonal_recent are not None:
       forecast = last_obs + (seasonal_target - seasonal_recent)
     This is the additive offset: it adjusts the most recent observation by the
     seasonal change observed last year between the same calendar points.
  6. Elif seasonal_target is not None: forecast = seasonal_target.
  7. Else: forecast = last_obs.
  8. Clamp to max(0, forecast), ensure finite.
  9. Write to ./working/prediction.json.

Rationale:
  The parent (n040) used ratio-scaled seasonal naive for long lags (>42 days),
  which over-adjusts when the current season's level differs from last year's.
  The additive offset (n019, MAE 399.43) outperformed the hybrid (n040, MAE
  418.33) by 18.9 MAE, with the entire degradation attributable to the 7
  long-lag origins where the multiplicative ratio amplifies the seasonal level
  difference rather than adding it. This implementation uses the additive
  offset uniformly for all lag lengths.

Control input trace:
  target_end_date = 2024-11-16
  last_observed_date = 2024-04-27, last_observed_value = 150
  target_last_year = 2024-11-16 - 364 days = 2023-11-18 → seasonal_target = 373
  recent_last_year = 2024-04-27 - 364 days = 2023-04-29 → seasonal_recent = 110
  Both not None → forecast = 150 + (373 - 110) = 413.0 ✓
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

        # Compute target_last_year = target_end_date - 364 days
        target_last_year = target_end_date - pd.Timedelta(days=364)
        seasonal_target = find_closest_value(df, target_last_year)

        # Compute recent_last_year = last_observed_date - 364 days
        recent_last_year = last_observed_date - pd.Timedelta(days=364)
        seasonal_recent = find_closest_value(df, recent_last_year)

        # Main logic: additive offset for all lags
        if seasonal_target is not None and seasonal_recent is not None:
            prediction = last_observed_value + (seasonal_target - seasonal_recent)
        elif seasonal_target is not None:
            prediction = seasonal_target
        else:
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