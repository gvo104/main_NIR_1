#!/usr/bin/env python3
"""
Seasonal ratio forecast for weekly Florida influenza hospital admissions.

Mechanism: The forecast is the last observed value multiplied by a seasonal ratio
computed from prior-year data. Specifically:
- ratio = v_prior_target / v_prior_last
  where v_prior_target is the admissions value at the history date closest to
  (target_end_date - 365 days), and v_prior_last is the admissions value at the
  history date closest to (last_obs_date - 365 days).
- prediction = last_value * ratio (ratio clamped to [0.1, 10.0], prediction clipped to >= 0)

This preserves the current season's relative intensity (unlike the parent's additive
anchor which replaces it entirely with a prior-year value) while adjusting for the
seasonal position shift between the last observation and the target week. For
short-lag origins the ratio is near 1 (reducing to persistence); for long-lag origins
it captures seasonal amplification from low to peak season.

Fallback: If v_prior_last is zero or either prior-year reference is not found,
prediction = last_value (persistence).

No training, randomness, or network access required. Runtime is trivial.
"""

import json
import os
import math
import pandas as pd


def find_nearest_value(df, candidate_date):
    """Find the admissions value from the row with date closest to candidate_date.
    Ties broken by earlier date. Returns None if df is empty."""
    if df.empty:
        return None
    distances = (df["date"] - candidate_date).abs()
    min_dist = distances.min()
    candidates = df[distances == min_dist]
    best_row = candidates.sort_values("date").iloc[0]
    return float(best_row["admissions"])


def main():
    # Read input
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    if os.path.exists(history_path):
        df = pd.read_csv(history_path)
    else:
        df = pd.DataFrame(columns=["date", "admissions"])

    # Fallback: if history is empty or missing admissions column, output 0
    if df.empty or "admissions" not in df.columns:
        prediction = 0.0
    else:
        # Parse dates and coerce admissions to float
        df["date"] = pd.to_datetime(df["date"])
        df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce")

        # Sort by date and drop non-finite rows
        df = df.sort_values("date").reset_index(drop=True)
        df = df.dropna(subset=["date", "admissions"])
        df = df[df["admissions"].apply(math.isfinite)]

        if df.empty:
            prediction = 0.0
        else:
            # Get last observation
            last_row = df.iloc[-1]
            last_date = last_row["date"]
            last_value = float(last_row["admissions"])

            # Compute candidate dates (prior-year equivalents)
            candidate_t = target_end_date - pd.Timedelta(days=365)
            candidate_l = last_date - pd.Timedelta(days=365)

            # Find prior-year values
            v_prior_target = find_nearest_value(df, candidate_t)
            v_prior_last = find_nearest_value(df, candidate_l)

            # Apply ratio mechanism
            if (
                v_prior_last is not None
                and v_prior_target is not None
                and v_prior_last > 0
            ):
                ratio = v_prior_target / v_prior_last
                # Clamp ratio to [0.1, 10.0]
                ratio = max(0.1, min(10.0, ratio))
                prediction = last_value * ratio
            else:
                # Fallback: persistence
                prediction = last_value

            # Clip to nonnegative
            prediction = max(0.0, prediction)

    # Ensure it's finite
    if not math.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
