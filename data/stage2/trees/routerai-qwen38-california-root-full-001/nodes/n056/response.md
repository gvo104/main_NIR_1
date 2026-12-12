```python
"""
Multi-week median ratio scaling for short-lag origins.

Mechanism:
1. Read history.csv and task.json.
2. Compute gap_days = (target_end_date - last_obs_date).days.
3. If gap_days <= 28 (short-lag):
   a. target_cand = target_end_date - 364 days
   b. prior_target_val = find_nearest_obs(df, target_cand)
   c. For each of the last min(4, len(df)) observations (dates d_i, values v_i):
      compute prior_i = find_nearest_obs(df, d_i - 364 days).
      If prior_i > 0, compute ratio_i = prior_target_val / prior_i.
   d. If at least 2 valid ratios exist: median_ratio = median(ratios)
      prediction = last_obs * median_ratio
   e. If only 1 valid ratio: prediction = last_obs * that_ratio
   f. If 0 valid ratios: prediction = last_obs (persistence fallback)
4. If gap_days > 28 (long-lag): use parent's window-mean logic unchanged
   (±14d, ±28d, median, 0).
5. Clamp to [0, inf). Write to ./working/prediction.json.

Applicability:
- Short-lag origins: The median of multiple prior-year ratios is more robust
  to individual noisy observations than a single ratio. This preserves the
  seasonal trajectory signal while reducing variance in the ratio estimate,
  lowering MAE on the 28 short-lag origins where most error accumulates.
- Long-lag origins: Recent data is stale; rely on prior-year seasonal signal
  via window mean.

Deviation from direction: None. Implementation follows the direction exactly.

Check trace:
- target_end_date = 2024-11-23, last_obs_date = 2024-11-09, gap = 14 days
- target_cand = 2023-11-24, nearest obs = 2023-11-25 (459) → prior_target_val = 459
- Last 4 obs: (2024-11-09, 142), (2024-11-02, 89), (2024-10-26, 130), (2024-10-19, 70)
- prior_1 = nearest to 2023-11-09 → 2023-11-11 (231), ratio_1 = 459/231 ≈ 1.987
- prior_2 = nearest to 2023-11-02 → (from full 111-row history)
- prior_3 = nearest to 2023-10-26 → (from full 111-row history)
- prior_4 = nearest to 2023-10-19 → (from full 111-row history)
- prediction = 142 * median(valid_ratios), finite and > 0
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
            # Short-lag: multi-week median ratio scaling
            target_cand = target_end_date - pd.Timedelta(days=364)
            prior_target_val = find_nearest_obs(df, target_cand)

            # Get last min(4, len(df)) observations
            n_recent = min(4, len(df))
            recent = df.iloc[-n_recent:]

            ratios = []
            for _, row in recent.iterrows():
                d_i = row["date"]
                prior_i = find_nearest_obs(df, d_i - pd.Timedelta(days=364))
                if prior_i > 0:
                    ratio_i = prior_target_val / prior_i
                    ratios.append(ratio_i)

            if len(ratios) >= 2:
                median_ratio = float(np.median(ratios))
                prediction = last_obs * median_ratio
            elif len(ratios) == 1:
                prediction = last_obs * ratios[0]
            else:
                # 0 valid ratios (all prior_i == 0): persistence fallback
                prediction = last_obs
        else:
            # Long-lag: prior-year window mean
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