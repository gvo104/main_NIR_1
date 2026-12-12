"""
Seasonal-ratio short-lag with persistence fallback for weekly CA influenza hospital admissions.

Mechanism:
- Compute gap_days = (target_end_date - last_observation_date).days
- If gap_days <= 28 (short-lag):
  - Compute prior-year reference dates: last_obs_py = last_obs_date - 364 days,
    target_py = target_end_date - 364 days.
  - Find the observation nearest to last_obs_py (within 7 days, tie-break toward later date) -> val_py_last.
  - Find the observation nearest to target_py (within 7 days, tie-break toward later date) -> val_py_target.
  - If both found and val_py_last > 0: ratio = val_py_target / val_py_last
    prediction = last_obs_val * ratio
  - If ratio > 5 or ratio < 0.2: fall back to persistence (last_obs_val).
  - If either prior-year value not found or val_py_last == 0: fall back to persistence (last_obs_val).
- If gap_days > 28 (long-lag):
  - Use prior-year same-week analogue (target_end_date - 364 days),
    finding the nearest observation within 7 days (ties broken toward later date).
    Fallback chain: median within 28 days of candidate, overall median, 0.

Applicability: For short-lag origins where the epidemic is in a ramp-up phase, the
prior-year week-over-week ratio captures the seasonal growth trajectory better than
persistence or averaging. The ratio scales the current level by the same growth factor
observed at the corresponding point in the prior epidemic season.

No material deviation from the planner direction.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_obs(df, target_date, max_days=7):
    """Find the observation nearest to target_date within max_days.
    Tie-break: prefer later date. Returns None if no observation found."""
    diff = (df["date"] - target_date).abs()
    mask = diff <= pd.Timedelta(days=max_days)
    if not mask.any():
        return None
    candidates = df[mask].copy()
    candidates["dist"] = (candidates["date"] - target_date).abs()
    candidates = candidates.sort_values(["dist", "date"], ascending=[True, False])
    return float(candidates.iloc[0]["admissions"])


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_obs_date = df.iloc[-1]["date"]
        last_obs_val = float(df.iloc[-1]["admissions"])
        gap_days = (target_end_date - last_obs_date).days

        if gap_days <= 28:
            # Short-lag: seasonal ratio approach
            last_obs_py = last_obs_date - pd.Timedelta(days=364)
            target_py = target_end_date - pd.Timedelta(days=364)

            val_py_last = find_nearest_obs(df, last_obs_py, max_days=7)
            val_py_target = find_nearest_obs(df, target_py, max_days=7)

            if (
                val_py_last is not None
                and val_py_target is not None
                and val_py_last > 0
            ):
                ratio = val_py_target / val_py_last
                if 0.2 <= ratio <= 5.0:
                    prediction = last_obs_val * ratio
                else:
                    prediction = last_obs_val  # persistence fallback
            else:
                prediction = last_obs_val  # persistence fallback
        else:
            # Long-lag: prior-year same-week analogue
            cand = target_end_date - pd.Timedelta(days=364)

            diff = (df["date"] - cand).abs()
            mask_7 = diff <= pd.Timedelta(days=7)

            if mask_7.any():
                candidates = df[mask_7].copy()
                candidates["dist"] = (candidates["date"] - cand).abs()
                candidates = candidates.sort_values(
                    ["dist", "date"], ascending=[True, False]
                )
                prediction = float(candidates.iloc[0]["admissions"])
            else:
                # Fallback 1: median of rows within 28 days of cand
                mask_28 = (df["date"] - cand).abs() <= pd.Timedelta(days=28)
                if mask_28.any():
                    prediction = float(df.loc[mask_28, "admissions"].median())
                else:
                    # Fallback 2: overall median
                    prediction = float(df["admissions"].median())

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
