

```python
"""
Damped seasonal ratio blend for weekly Illinois influenza hospital admissions.

Mechanism:
  - Compute target_lag_days = (target_end_date - last_obs_date).days.
  - If target_lag_days <= 14 (short-lag):
    (1) Compute ly_same: obs closest to (last_obs_date - 365d) within ±10d.
    (2) Compute ly_target: obs closest to (target_end_date - 365d) within ±10d.
    (3) If both found, ly_same > 0, and n_rows >= 53:
         ratio = ly_target / ly_same
         ratio = clip(ratio, 0.3, 3.0)
         prediction = 0.6 * last_obs + 0.4 * last_obs * ratio
    (4) Fallback: prediction = last_obs
  - If target_lag_days > 14 (long-lag):
    Seasonal analogue logic (unchanged from parent).
  - Clip prediction to [0, inf]. Fallback to 0.0 if history empty.

Applicability:
  - Damping the ratio to 40% weight preserves seasonal directional signal while
    reducing noise from the raw ratio, which can amplify errors when the seasonal
    shape differs year-over-year. This recovers most of the persistence advantage
    while retaining some ratio benefit during clear seasonal phases.

Deviation from parent:
  - Replaces pure ratio (last_obs * ratio) with a damped blend:
    0.6 * last_obs + 0.4 * last_obs * ratio, with ratio clipped to [0.3, 3.0].
  - The long-lag branch is unchanged from the parent.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    if n_rows == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        last_obs = float(df["admissions"].iloc[-1])
        target_lag_days = (target_end_date - last_obs_date).days

        if target_lag_days <= 14:
            # Damped seasonal ratio blend
            target_minus_1yr = target_end_date - pd.Timedelta(days=365)
            last_obs_minus_1yr = last_obs_date - pd.Timedelta(days=365)

            # Find observation closest to (last_obs_date - 365 days) within ±10 days
            date_diffs_same = (df["date"] - last_obs_minus_1yr).abs()
            closest_same_idx = date_diffs_same.idxmin()
            closest_same_diff = date_diffs_same[closest_same_idx]

            ly_same = None
            if closest_same_diff <= pd.Timedelta(days=10):
                ly_same = float(df.loc[closest_same_idx, "admissions"])

            # Find observation closest to target_minus_1yr within ±10 days
            date_diffs_target = (df["date"] - target_minus_1yr).abs()
            closest_target_idx = date_diffs_target.idxmin()
            closest_target_diff = date_diffs_target[closest_target_idx]

            ly_target = None
            if closest_target_diff <= pd.Timedelta(days=10):
                ly_target = float(df.loc[closest_target_idx, "admissions"])

            # Apply damped ratio method or fallback to persistence
            if (
                ly_same is not None
                and ly_same > 0
                and ly_target is not None
                and n_rows >= 53
            ):
                ratio = ly_target / ly_same
                ratio = float(np.clip(ratio, 0.3, 3.0))
                prediction = 0.6 * last_obs + 0.4 * last_obs * ratio
            else:
                prediction = last_obs
        else:
            # Long-lag: seasonal analogue (unchanged from parent)
            if n_rows < 53:
                target_month = target_end_date.month
                months_in_range = {
                    ((target_month - 1) % 12) + 1,
                    target_month,
                    ((target_month + 1) % 12) + 1,
                }
                mask = df["date"].dt.month.isin(months_in_range)
                if mask.sum() > 0:
                    prediction = float(df.loc[mask, "admissions"].median())
                else:
                    prediction = float(df["admissions"].median())
            else:
                target_minus_1yr = target_end_date - pd.Timedelta(days=365)
                date_diffs = (df["date"] - target_minus_1yr).abs()
                closest_idx = date_diffs.idxmin()
                closest_diff = date_diffs[closest_idx]

                if closest_diff <= pd.Timedelta(days=14):
                    prediction = float(df.loc[closest_idx, "admissions"])
                else:
                    n_nearest = min(3, n_rows)
                    nearest_indices = date_diffs.nsmallest(n_nearest).index
                    prediction = float(df.loc[nearest_indices, "admissions"].mean())

    # Ensure finite and nonnegative
    if not np.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```