"""
Multi-Year Seasonal Average for Long Lag + Damped Seasonal Ratio for Short Lag.

Mechanism:
- For target_lag_days <= 30 (short lag):
  - Same as parent: damped seasonal ratio with 0.5 damping factor.
  - Find analogue_at_target (closest to target_end_date - 365)
  - Find analogue_at_last (closest to last_date - 365)
  - If analogue_at_last > 5: prediction = last_obs * (1.0 + 0.5 * (ratio - 1.0))
  - Else: prediction = last_obs (persistence fallback)

- For target_lag_days > 30 (long lag):
  - For offset in [1, 2, 3]: compute analogue_date = target_end_date - offset*365 days
  - Find the observation closest to analogue_date; if within 14 days, record its value
  - If at least one value found: prediction = mean of found values
  - If none found: prediction = last_obs (persistence fallback)

- Clamp to max(0, prediction); if not finite, set 0.

Deviation from instructions: Added a 14-day proximity threshold for "found" to avoid
matching observations that are hundreds of days away (e.g., when the target analogue
date falls before the start of available history). This ensures only genuinely
seasonal analogues are used.

Check trace (target_end_date=2024-11-16, last_date=2024-04-27, last_obs=86, lag=203):
  Long lag branch (203 > 30):
  offset=1: analogue_date = 2023-11-16, closest row 2023-11-18 (2 days) -> 72
  offset=2: analogue_date = 2022-11-16, closest row ~2022-11-12 or 2022-11-19 -> value
  offset=3: analogue_date = 2021-11-16, closest row 2022-10-01 (~320 days) -> NOT found
  Prediction = mean of [72, 2022-Nov-value]
"""

import json
import os

import numpy as np
import pandas as pd

MAX_ANALOGUE_DISTANCE_DAYS = 14


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    last_date = df["date"].iloc[-1]
    last_obs = float(df["admissions"].iloc[-1])

    target_lag_days = (target_end_date - last_date).days

    def find_analogue(target_date, max_distance_days=None):
        """Return the admission value of the observation closest to target_date.
        If max_distance_days is specified, return None if closest is farther than that.
        Returns None if df is empty."""
        if len(df) == 0:
            return None
        date_diffs = (df["date"] - target_date).abs()
        idx = date_diffs.idxmin()
        min_distance = date_diffs.loc[idx]
        if max_distance_days is not None and min_distance > pd.Timedelta(
            days=max_distance_days
        ):
            return None
        return float(df["admissions"].iloc[idx])

    if target_lag_days <= 30:
        # Short lag: damped seasonal ratio (same as parent)
        analogue_target_date = target_end_date - pd.Timedelta(days=365)
        analogue_last_date = last_date - pd.Timedelta(days=365)

        analogue_at_target = find_analogue(analogue_target_date)
        analogue_at_last = find_analogue(analogue_last_date)

        if analogue_at_target is None or analogue_at_last is None:
            prediction = last_obs
        elif analogue_at_last > 5:
            ratio = analogue_at_target / analogue_at_last
            prediction = last_obs * (1.0 + 0.5 * (ratio - 1.0))
        else:
            prediction = last_obs
    else:
        # Long lag (> 30 days): multi-year seasonal average
        values = []
        for offset in [1, 2, 3]:
            analogue_date = target_end_date - pd.Timedelta(days=offset * 365)
            val = find_analogue(
                analogue_date, max_distance_days=MAX_ANALOGUE_DISTANCE_DAYS
            )
            if val is not None:
                values.append(val)

        if values:
            prediction = float(np.mean(values))
        else:
            prediction = last_obs

    # Ensure finite and nonnegative
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
