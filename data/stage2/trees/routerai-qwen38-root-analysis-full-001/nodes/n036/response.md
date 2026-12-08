```python
"""
Uniform seasonal point-ratio for one-week-ahead forecasting of weekly US influenza hospital admissions.

Mechanism:
- Computes S_target: the nearest observation to (target_end_date - 364 days), searched within ±14 then ±28 days.
- Computes S_recent: the nearest observation to (last_obs_date - 364 days), searched within ±14 then ±28 days.
- For ALL origins (regardless of lag): if S_recent is found and > 0, compute ratio = last_obs_value / S_recent,
  clip to [0.5, 2.0], and set prediction = S_target * ratio.
- If S_recent is not found or is zero, fall back to prediction = S_target.
- If S_target is not found or is zero, fall back to mean of observations in target month ± 1 month;
  if that subset is empty, use overall mean.
- Ensure the final prediction is finite and nonnegative.

Deviation from parent (n017):
- Removed the h <= 4 / h > 4 branch split. The parent used a season-peak intensity ratio
  (peak of recent 26-week window / peak of prior 26-week window, clipped to [0.3, 3.0]) for
  long-lag origins. The direction identifies that the "prior window" in the parent actually
  captures the off-season (May–Oct) rather than the prior flu season, inflating the ratio
  and over-predicting November. The uniform point-ratio (last_obs / its own 364-day-prior
  reference) compares the same seasonal phase across years and should reduce long-lag MAE
  while preserving short-lag performance.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_value(df, target_date, window_days=14):
    """
    Find the value in df closest to target_date within window_days.
    Returns None if no observation exists within the window.
    """
    lower = target_date - pd.Timedelta(days=window_days)
    upper = target_date + pd.Timedelta(days=window_days)
    mask = (df["date"] >= lower) & (df["date"] <= upper)
    subset = df[mask]
    if len(subset) == 0:
        return None
    diffs = (subset["date"] - target_date).abs()
    idx = diffs.idxmin()
    return float(subset.loc[idx, "admissions"])


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        # Last observation
        last_obs_date = df["date"].iloc[-1]
        last_obs_value = float(df["admissions"].iloc[-1])

        # Step 1: Compute S_target (seasonal reference for target week)
        seasonal_target_date = target_end_date - pd.Timedelta(days=364)
        S_target = find_nearest_value(df, seasonal_target_date, window_days=14)

        # Try wider window if not found
        if S_target is None:
            S_target = find_nearest_value(df, seasonal_target_date, window_days=28)

        if S_target is not None and S_target > 0:
            # Step 2: Compute S_recent (seasonal reference for last observation)
            seasonal_recent_date = last_obs_date - pd.Timedelta(days=364)
            S_recent = find_nearest_value(df, seasonal_recent_date, window_days=14)

            if S_recent is None:
                S_recent = find_nearest_value(df, seasonal_recent_date, window_days=28)

            if S_recent is not None and S_recent > 0:
                # Uniform point-ratio for all origins
                ratio = last_obs_value / S_recent
                ratio = float(np.clip(ratio, 0.5, 2.0))
                prediction = S_target * ratio
            else:
                # S_recent not found or zero: use pure seasonal naive
                prediction = S_target
        else:
            # S_target not found or zero: fallback to mean of observations in target month ± 1 month
            target_month = target_end_date.month
            months_in_range = {
                ((target_month - 2) % 12) + 1,  # month - 1
                target_month,
                (target_month % 12) + 1,  # month + 1
            }
            month_mask = df["date"].dt.month.isin(months_in_range)
            subset = df[month_mask]
            if len(subset) > 0:
                prediction = float(subset["admissions"].mean())
            else:
                prediction = float(df["admissions"].mean())

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```