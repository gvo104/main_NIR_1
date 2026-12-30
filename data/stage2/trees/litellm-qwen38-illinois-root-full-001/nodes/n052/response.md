

```python
#!/usr/bin/env python3
"""
Seasonal ratio with reliability guard for one-week-ahead point forecasting
of weekly Illinois influenza hospital admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days > 28 (long-lag branch): use annual analogue logic
  (closest observation to target_end_date - 364 days, with ±7 then ±14 day
  windows, fallback to prior-year month median, then overall median).
- If lag_days <= 28 (short-lag branch):
  1. Find the observation closest to (last_observed_date - 364 days) within
     ±14 days → v_curr_ly.
  2. Find the observation closest to (target_end_date - 364 days) within
     ±14 days → v_target_ly.
  3. If both found: compute ratio R = v_target_ly / v_curr_ly.
     - If v_curr_ly >= 5 and 0.5 <= R <= 3.0: forecast = last_value * R.
     - Else: forecast = last_value (persistence fallback).
  4. If either anchor has no observation within ±14 days: forecast = last_value.
- Clamp to max(0, forecast). If history is empty, forecast = 0.0.

This captures seasonal growth/decline that persistence discards. During rising
flu seasons (the dominant short-lag scenario), the ratio scales the last
observed value by last year's local trend, substantially reducing
underprediction. The reliability guard (denominator >= 5, ratio in [0.5, 3.0])
prevents unreliable ratios from causing harm.
"""

import json
import os
import pandas as pd


def find_closest(df, anchor_date, max_days=14):
    """Find the admissions value of the observation closest to anchor_date
    within max_days. Returns None if no observation is within the window."""
    date_diffs = (df["date"] - anchor_date).abs()
    mask = date_diffs <= pd.Timedelta(days=max_days)
    if not mask.any():
        return None
    candidates = df[mask]
    closest_idx = (candidates["date"] - anchor_date).abs().idxmin()
    return float(df.loc[closest_idx, "admissions"])


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback: empty history
    if len(df) == 0:
        forecast = 0.0
    else:
        last_observed_date = df["date"].iloc[-1]
        last_value = float(df["admissions"].iloc[-1])
        lag_days = (target_end_date - last_observed_date).days

        if lag_days <= 28:
            # Short-lag branch: seasonal ratio with reliability guard
            anchor_curr = last_observed_date - pd.Timedelta(days=364)
            anchor_target = target_end_date - pd.Timedelta(days=364)

            v_curr_ly = find_closest(df, anchor_curr, max_days=14)
            v_target_ly = find_closest(df, anchor_target, max_days=14)

            if v_curr_ly is not None and v_target_ly is not None and v_curr_ly >= 5:
                R = v_target_ly / v_curr_ly
                if 0.5 <= R <= 3.0:
                    forecast = last_value * R
                else:
                    forecast = last_value
            else:
                forecast = last_value
        else:
            # Long-lag branch: annual analogue logic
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

    # Clamp to nonnegative
    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```