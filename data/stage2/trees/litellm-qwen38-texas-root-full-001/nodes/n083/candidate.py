"""
Two-week averaged additive seasonal offset for weekly Texas influenza hospital admissions.

Mechanism:
  1. Read task.json for target_end_date; read history.csv, sort by date.
  2. If history is empty, predict 0.
  3. Compute current_level = mean of the last 2 observations (or last 1 if only 1 row).
  4. Compute target_last_year = target_end_date - 364 days (exactly 52 weeks).
     Find seasonal_target via exact or ±7-day match in history.
  5. Compute recent_last_year = last_observed_date - 364 days.
     Find seasonal_recent via exact or ±7-day match in history.
  6. If both seasonal_target and seasonal_recent are not None:
       forecast = current_level + (seasonal_target - seasonal_recent)
  7. Elif seasonal_target is not None: forecast = seasonal_target.
  8. Else: forecast = last_obs.
  9. Clamp to max(0, forecast), ensure finite.

Deviation from parent:
  The parent used a single last observation as the base level and had a separate
  ratio-scaled branch for long lags (>42 days). This implementation replaces the
  base with the 2-week mean to reduce sensitivity to single-week spikes, and uses
  the additive offset uniformly regardless of lag length. The additive form is
  preferred here because the seasonal offset (seasonal_target - seasonal_recent)
  is already a level difference, and adding it to a smoothed base avoids the
  instability of ratio scaling when seasonal_recent is small.

Control input trace:
  target_end_date = 2024-11-23
  Last two observations: 2024-11-09 (182), 2024-11-02 (95)
  current_level = (182 + 95) / 2 = 138.5
  target_last_year = 2024-11-23 - 364 days = 2023-11-25 → seasonal_target = 534
  recent_last_year = 2024-11-09 - 364 days = 2023-11-11 → seasonal_recent = 427
  forecast = 138.5 + (534 - 427) = 138.5 + 107 = 245.5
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

        # Step 3: current_level = mean of last 2 observations (or last 1 if only 1 row)
        if n >= 2:
            current_level = (
                float(df.iloc[-1]["admissions"]) + float(df.iloc[-2]["admissions"])
            ) / 2.0
        else:
            current_level = last_observed_value

        # Step 4: target_last_year = target_end_date - 364 days
        target_last_year = target_end_date - pd.Timedelta(days=364)
        seasonal_target = find_closest_value(df, target_last_year)

        # Step 5: recent_last_year = last_observed_date - 364 days
        recent_last_year = last_observed_date - pd.Timedelta(days=364)
        seasonal_recent = find_closest_value(df, recent_last_year)

        # Steps 6-8: Main logic
        if seasonal_target is not None and seasonal_recent is not None:
            # Additive seasonal offset with smoothed base
            prediction = current_level + (seasonal_target - seasonal_recent)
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
