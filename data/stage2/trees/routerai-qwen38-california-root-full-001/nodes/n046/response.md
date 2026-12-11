```python
"""
Multi-year seasonal-ratio short-lag with persistence fallback for weekly CA influenza hospital admissions.

Mechanism:
- Compute gap_days = (target_end_date - last_observation_date).days
- If gap_days <= 28 (short-lag):
  - For y = 1, 2, 3, ... while last_date - 364*y >= first_date - 7 days:
    - Find nearest observation to (last_date - 364*y) within 7 days (tie later)
    - Find nearest observation to (target_end_date - 364*y) within 7 days (tie later)
    - If both found and denominator > 0, store ratio = target_val / last_val
  - If no ratios stored, predict last_val (persistence)
  - Otherwise, compute median of stored ratios
  - If 0.25 <= median_ratio <= 4.0, predict last_val * median_ratio
  - Otherwise, predict last_val (persistence)
- If gap_days > 28 (long-lag):
  - Use prior-year same-week analogue (target_end_date - 364 days),
    finding the nearest observation within 7 days (ties broken toward later date).
    Fallback chain: median within 28 days of candidate, overall median, 0.

Applicability: For short-lag origins where the epidemic is in a ramp-up or decline phase,
using the median of all available prior-year week-over-week ratios reduces the variance
of the single-year ratio estimate, leading to more stable short-horizon forecasts.

Deviation from parent: Instead of using only the y=1 prior-year ratio, this implementation
collects ratios from all available prior years and uses their median, as specified by the
planner direction. The ratio bounds are tightened from [0.2, 5.0] to [0.25, 4.0] per the
planner.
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
        first_date = df.iloc[0]["date"]
        gap_days = (target_end_date - last_obs_date).days

        if gap_days <= 28:
            # Short-lag: multi-year seasonal ratio approach
            ratios = []
            y = 1
            while True:
                last_py = last_obs_date - pd.Timedelta(days=364 * y)
                if last_py < first_date - pd.Timedelta(days=7):
                    break
                target_py = target_end_date - pd.Timedelta(days=364 * y)

                val_py_last = find_nearest_obs(df, last_py, max_days=7)
                val_py_target = find_nearest_obs(df, target_py, max_days=7)

                if (
                    val_py_last is not None
                    and val_py_target is not None
                    and val_py_last > 0
                ):
                    ratio = val_py_target / val_py_last
                    if np.isfinite(ratio) and ratio > 0:
                        ratios.append(ratio)
                y += 1

            if not ratios:
                prediction = last_obs_val  # persistence fallback
            else:
                median_ratio = float(np.median(ratios))
                if 0.25 <= median_ratio <= 4.0:
                    prediction = last_obs_val * median_ratio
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
```