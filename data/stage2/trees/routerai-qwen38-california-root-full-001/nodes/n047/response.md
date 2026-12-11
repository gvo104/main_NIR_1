```python
"""
Multi-year seasonal median long-lag with seasonal-ratio short-lag for weekly CA influenza hospital admissions.

Mechanism:
- Compute gap_days = (target_end_date - last_observation_date).days
- If gap_days <= 28 (short-lag):
  - Seasonal ratio approach: find nearest observations within 7 days of
    last_obs_date - 364 and target_end_date - 364 (tie-break toward later date).
  - If both found and denominator > 0 and ratio in [0.2, 5.0]:
    prediction = last_obs_val * ratio
  - Otherwise: prediction = last_obs_val (persistence fallback)
- If gap_days > 28 (long-lag):
  - For y = 1, 2, ... while (target_end_date - 364*y) >= (first_date - 7 days):
    - Collect ALL admission values from observations within 7 days of (target_end_date - 364*y)
  - If any values collected: prediction = median of all collected values
  - Fallback 1: median of observations within 28 days of (target_end_date - 364 days)
  - Fallback 2: overall median of all observations
  - Fallback 3: 0

Applicability: For long-lag origins (gap > 28 days), the single previous-year nearest week
can be noisy. Taking the median across all available years in the same seasonal window
provides a more stable prior-year winter forecast and reduces long-lag MAE.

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
            # Long-lag: multi-year seasonal median
            first_date = df.iloc[0]["date"]
            collected = []

            y = 1
            while True:
                candidate_date = target_end_date - pd.Timedelta(days=364 * y)
                if candidate_date < first_date - pd.Timedelta(days=7):
                    break
                # Find all observations within 7 days of candidate_date
                mask = (df["date"] - candidate_date).abs() <= pd.Timedelta(days=7)
                if mask.any():
                    collected.extend(df.loc[mask, "admissions"].tolist())
                y += 1

            if collected:
                prediction = float(np.median(collected))
            else:
                # Fallback 1: median within 28 days of target_end_date - 364 days
                cand = target_end_date - pd.Timedelta(days=364)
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