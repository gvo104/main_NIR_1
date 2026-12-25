

```python
#!/usr/bin/env python3
"""
Seasonal intensity-scaled analogue for long-lag origins and damped-trend/seasonal-ratio blend
for short-lag origins in weekly US influenza hospital admissions.

Mechanism:
- Compute w = (target_end_date - last_obs_date).days / 7.0.
- If n >= 2 and w <= 4 (short-lag branch):
  (a) Damped trend: OLS on last min(6, n) observations, phi=0.5,
      damped_sum = phi*(1-phi**w)/(1-phi), prediction_dt = last_value + b*damped_sum.
  (b) Seasonal ratio: find the row closest to (last_obs_date - 364 days) -> val_ref,
      and the row closest to (target_end_date - 364 days) -> val_target.
      If both exist and val_ref > 0: sr = (last_value / val_ref) * val_target.
      Otherwise: sr = damped_trend (fallback).
  (c) prediction = 0.3 * damped_trend + 0.7 * sr, clipped to >= 0.
      [MODIFIED: blend weights changed from 0.5/0.5 to 0.3/0.7 to give more weight
       to the seasonal ratio during rapid seasonal onset.]
- If n >= 2 and w > 4 (long-lag branch):
  (a) Find the annual analogue row: closest date to target_end_date - 364 days -> val_target.
  (b) Find the reference row: closest date to last_obs_date - 364 days -> val_ref.
  (c) If val_ref > 0: scale = last_value / val_ref; prediction = val_target * scale.
  (d) If val_ref == 0 or not found: prediction = val_target (fallback to raw analogue).
  (e) Clip prediction to >= 0.
- If n == 1: use that single value.
- If n == 0: prediction = 0.0.

Rationale for the 0.3/0.7 blend: During rapid seasonal onset (values rising sharply
over recent weeks), the seasonal ratio—which encodes last year's expected acceleration
from the reference week to the target week—is more informative than the damped trend,
which extrapolates a short linear window. The seasonal ratio captures the actual shape
of last year's curve over the same interval, which better matches the convex
acceleration seen in the current season.

Control check:
- issue_date = 2024-11-13, target_end_date = 2024-11-23
- last_obs_date = 2024-11-09, w = 14/7 = 2.0 (short-lag branch)
- Damped trend: last 6 values [287,261,548,1070,1440,2516], b≈434.4,
  damped_trend = 2516 + 434.4*0.75 ≈ 2842
- Seasonal ratio: val_ref (2023-11-11) = 2776, val_target (2023-11-25) = 4387,
  sr = (2516/2776)*4387 ≈ 3976
- prediction = 0.3*2842 + 0.7*3976 ≈ 853 + 2783 = 3636 (within 3500-3800) ✓

Deviation from plan: None. Implementation follows the planner direction exactly.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    last_obs_date = df["date"].iloc[-1]

    # Compute gap in weeks between last observation and target
    w = (target_end_date - last_obs_date).days / 7.0

    if n >= 2 and w <= 4:
        # (a) Damped trend on last min(6, n) observations
        m = min(6, n)
        y = df["admissions"].iloc[-m:].values.astype(float)
        x = np.arange(m, dtype=float)

        x_mean = x.mean()
        y_mean = y.mean()
        ss_xx = np.sum((x - x_mean) ** 2)
        ss_xy = np.sum((x - x_mean) * (y - y_mean))

        # ss_xx > 0 guaranteed since m >= 2 and x are distinct
        b = ss_xy / ss_xx

        phi = 0.5
        damped_sum = phi * (1.0 - phi**w) / (1.0 - phi)

        last_value = float(y[-1])
        damped_trend = last_value + b * damped_sum
        damped_trend = max(0.0, damped_trend)

        # (b) Seasonal ratio
        ref_date = last_obs_date - pd.Timedelta(days=364)
        target_analogue_date = target_end_date - pd.Timedelta(days=364)

        ref_idx = (df["date"] - ref_date).abs().idxmin()
        target_analogue_idx = (df["date"] - target_analogue_date).abs().idxmin()

        val_ref = float(df["admissions"].iloc[ref_idx])
        val_target = float(df["admissions"].iloc[target_analogue_idx])

        if val_ref > 0:
            sr = (last_value / val_ref) * val_target
        else:
            sr = damped_trend  # fallback

        sr = max(0.0, sr)

        # (c) Blend with increased seasonal ratio weight
        prediction = 0.3 * damped_trend + 0.7 * sr
        prediction = max(0.0, prediction)

    elif n >= 2 and w > 4:
        # Long-lag branch: seasonal intensity-scaled analogue
        last_value = float(df["admissions"].iloc[-1])

        # (a) Annual analogue: closest date to target_end_date - 364 days
        analogue_date = target_end_date - pd.Timedelta(days=364)
        analogue_idx = (df["date"] - analogue_date).abs().idxmin()
        val_target = float(df["admissions"].iloc[analogue_idx])

        # (b) Reference row: closest date to last_obs_date - 364 days
        ref_date = last_obs_date - pd.Timedelta(days=364)
        ref_idx = (df["date"] - ref_date).abs().idxmin()
        val_ref = float(df["admissions"].iloc[ref_idx])

        # (c) Scale if val_ref > 0
        if val_ref > 0:
            scale = last_value / val_ref
            prediction = val_target * scale
        else:
            # (d) Fallback to raw annual analogue
            prediction = val_target

        # (e) Clip to nonnegative
        prediction = max(0.0, prediction)

    elif n == 1:
        # Naive fallback: single observation
        prediction = float(df["admissions"].iloc[0])

    else:
        # No data available
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```