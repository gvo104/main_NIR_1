```python
"""
Blend ratio-scaled with prior-year window mean for short-lag origins.

Mechanism:
1. Read history.csv and task.json.
2. Compute gap_days = (target_end_date - last_obs_date).days.
3. If gap_days <= 28 (short-lag):
   a. target_cand = target_end_date - 364 days
   b. prior_target_val = find_nearest_obs(df, target_cand)
   c. recent_cand = last_obs_date - 364 days
   d. prior_recent_val = find_nearest_obs(df, recent_cand)
   e. If prior_recent_val > 0: ratio = prior_target_val / prior_recent_val;
      pred_ratio = last_obs * ratio. Else: pred_ratio = last_obs.
   f. pred_prior = mean of all observations within ±14 days of target_cand.
      If no obs in ±14d, use ±28d. If still none, pred_prior = prior_target_val.
   g. prediction = 0.7 * pred_ratio + 0.3 * pred_prior
4. If gap_days > 28 (long-lag): use parent's window-mean logic unchanged.
5. Clamp to [0, inf). Write to ./working/prediction.json.

Applicability:
- The pure ratio-scaled prediction can overshoot when the prior-year ratio is
  extreme (prior_recent_val very small relative to prior_target_val). Blending
  with the prior-year target window mean provides a stabilizing anchor at the
  expected absolute seasonal level, reducing over-prediction on origins where
  the season ramps up sharply.

Check trace:
- target_end_date = 2024-11-23, last_obs_date = 2024-11-09, gap = 14 days
- target_cand = 2023-11-24, nearest obs = 2023-11-25 (459)
- recent_cand = 2023-11-10, nearest obs = 2023-11-11 (231)
- ratio = 459/231 ≈ 1.987, pred_ratio = 142 * 1.987 ≈ 282.1
- pred_prior = mean(459, 231) = 345 (both within ±14d of 2023-11-24)
- prediction = 0.7*282.1 + 0.3*345 ≈ 300.97
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_obs(df, target_date):
    """Find the admission value in df nearest to target_date by absolute date difference."""
    diff = (df["date"] - target_date).abs()
    idx = diff.idxmin()
    return float(df.loc[idx, "admissions"])


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        last_obs = float(df["admissions"].iloc[-1])
        gap_days = (target_end_date - last_obs_date).days

        if gap_days <= 28:
            # Short-lag: blend ratio-scaled with prior-year window mean
            target_cand = target_end_date - pd.Timedelta(days=364)
            recent_cand = last_obs_date - pd.Timedelta(days=364)

            prior_target_val = find_nearest_obs(df, target_cand)
            prior_recent_val = find_nearest_obs(df, recent_cand)

            # Ratio-scaled prediction
            if prior_recent_val > 0:
                ratio = prior_target_val / prior_recent_val
                pred_ratio = last_obs * ratio
            else:
                pred_ratio = last_obs

            # Prior-year window mean around target_cand
            diff_target = (df["date"] - target_cand).abs()
            mask_14 = diff_target <= pd.Timedelta(days=14)
            if mask_14.any():
                pred_prior = float(df.loc[mask_14, "admissions"].mean())
            else:
                mask_28 = diff_target <= pd.Timedelta(days=28)
                if mask_28.any():
                    pred_prior = float(df.loc[mask_28, "admissions"].mean())
                else:
                    pred_prior = prior_target_val

            # Blend: 70% ratio-scaled + 30% prior-year window mean
            prediction = 0.7 * pred_ratio + 0.3 * pred_prior
        else:
            # Long-lag: prior-year window mean (unchanged from parent)
            cand = target_end_date - pd.Timedelta(days=364)
            diff = (df["date"] - cand).abs()

            mask_14 = diff <= pd.Timedelta(days=14)
            if mask_14.any():
                prediction = float(df.loc[mask_14, "admissions"].mean())
            else:
                mask_28 = diff <= pd.Timedelta(days=28)
                if mask_28.any():
                    prediction = float(df.loc[mask_28, "admissions"].mean())
                else:
                    prediction = float(df["admissions"].median())

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```