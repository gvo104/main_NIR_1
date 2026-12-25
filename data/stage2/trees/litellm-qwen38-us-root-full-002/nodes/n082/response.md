

```python
#!/usr/bin/env python3
"""
Raw annual analogue for long-lag origins in weekly US influenza hospital admissions.

Mechanism:
- Compute w = (target_end_date - last_obs_date).days / 7.0.
- If n >= 2 and w <= 4 (short-lag branch, unchanged from parent):
  (a) Damped trend: OLS on last min(6, n) observations, phi=0.5,
      damped_sum = phi*(1-phi**w)/(1-phi), prediction_dt = last_value + b*damped_sum.
  (b) Seasonal ratio: find the row closest to (last_obs_date - 364 days) -> val_ref,
      and the row closest to (target_end_date - 364 days) -> val_target.
      If both exist and val_ref > 0: sr = (last_value / val_ref) * val_target.
      Otherwise: sr = damped_trend (fallback).
  (c) prediction = 0.5 * damped_trend + 0.5 * sr, clipped to >= 0.
- If n >= 2 and w > 4 (long-lag branch, MODIFIED per direction n040-d000):
  (a) Compute analogue_date = target_end_date - 364 days.
  (b) Find the row in history closest to analogue_date.
  (c) If the closest row is within 28 days of analogue_date:
        prediction = that row's admissions value (raw annual analogue).
  (d) Otherwise (fallback): damped trend on last min(6, n) observations,
        phi=0.5, damped_sum = phi*(1-phi**w)/(1-phi),
        prediction = last_value + b*damped_sum, clipped to >= 0.
  (e) Clip prediction to >= 0.
- If n == 1: use that single value.
- If n == 0: prediction = 0.0.

Rationale: The intensity-scaled analogue over-predicts for long-lag origins because
the ratio of post-peak (April) values does not linearly transfer to onset-week
(November) values. The raw annual analogue (last year's value at the target week)
is a more stable and less biased estimate for the 7 long-lag origins.

Control check:
- target_end_date = 2024-11-16, last_obs_date = 2024-04-27
- w = 203/7 ≈ 29 → long-lag branch
- analogue_date = 2024-11-16 - 364 = 2023-11-18
- Closest row to 2023-11-18: 2023-11-18 with admissions = 3422
- |2023-11-18 - 2023-11-18| = 0 days <= 28 → use raw analogue
- prediction = 3422 (matches expected)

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
        # Short-lag branch (unchanged from parent)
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

        # (c) Blend
        prediction = 0.5 * damped_trend + 0.5 * sr
        prediction = max(0.0, prediction)

    elif n >= 2 and w > 4:
        # Long-lag branch: raw annual analogue (MODIFIED)
        last_value = float(df["admissions"].iloc[-1])

        # (a) Compute analogue_date
        analogue_date = target_end_date - pd.Timedelta(days=364)

        # (b) Find closest row to analogue_date
        distances = (df["date"] - analogue_date).abs()
        closest_idx = distances.idxmin()
        closest_date = df["date"].iloc[closest_idx]
        val_target = float(df["admissions"].iloc[closest_idx])

        # (c) Check if within 28 days
        gap_days = abs((closest_date - analogue_date).days)

        if gap_days <= 28:
            # Use raw annual analogue
            prediction = val_target
        else:
            # (d) Fallback: damped trend
            m = min(6, n)
            y = df["admissions"].iloc[-m:].values.astype(float)
            x = np.arange(m, dtype=float)

            x_mean = x.mean()
            y_mean = y.mean()
            ss_xx = np.sum((x - x_mean) ** 2)
            ss_xy = np.sum((x - x_mean) * (y - y_mean))

            b = ss_xy / ss_xx

            phi = 0.5
            damped_sum = phi * (1.0 - phi**w) / (1.0 - phi)

            prediction = last_value + b * damped_sum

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