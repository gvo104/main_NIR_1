

```python
#!/usr/bin/env python3
"""
Exponential (log-linear) trend blend for short-lag origins in weekly US influenza
hospital admissions.

Mechanism:
- Compute w = (target_end_date - last_obs_date).days / 7.0.
- If n >= 2 and w <= 4:
  (a) Exponential trend: Take the last min(6, n) observations. Filter to positive
      values. If >= 3 positive values remain, fit OLS log(y_i) = a + b*t_i where
      t_i = 0, 1, ..., m-1. Exponential prediction = exp(a + b*(m-1+w)).
      If fewer than 3 positive values, fall back to the damped linear trend
      (parent mechanism).
  (b) Seasonal ratio: find the row closest to (last_obs_date - 364 days) -> val_ref,
      and the row closest to (target_end_date - 364 days) -> val_target.
      If both exist and val_ref > 0: sr = (last_value / val_ref) * val_target.
      Otherwise: sr = trend_component (fallback).
  (c) prediction = 0.5 * trend_component + 0.5 * sr, clipped to >= 0.
- If n >= 2 and w > 4: use annual analogue (row closest to target_end_date - 364 days).
- If n == 1: use that single value.
- If n == 0: prediction = 0.0.

Rationale: During rapid seasonal onset, weekly influenza admissions follow
approximately exponential growth. A log-linear trend fitted to recent rising
observations captures the convex acceleration that the parent's damped linear
trend systematically under-predicts. This reduces under-prediction bias on
short-lag origins during the rising phase of the season.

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
        m = min(6, n)
        y = df["admissions"].iloc[-m:].values.astype(float)
        x = np.arange(m, dtype=float)
        last_value = float(y[-1])

        # (a) Exponential (log-linear) trend
        positive_mask = y > 0
        y_pos = y[positive_mask]
        x_pos = x[positive_mask]
        m_pos = len(y_pos)

        if m_pos >= 3:
            # Fit OLS: log(y_i) = a + b * t_i
            log_y = np.log(y_pos)
            x_mean = x_pos.mean()
            ly_mean = log_y.mean()
            ss_xx = np.sum((x_pos - x_mean) ** 2)
            ss_xy = np.sum((x_pos - x_mean) * (log_y - ly_mean))

            if ss_xx > 0:
                b = ss_xy / ss_xx
                a = ly_mean - b * x_mean
                # Prediction at time m_pos - 1 + w (extrapolate w weeks beyond last positive obs)
                # Note: we use the index of the last positive observation in the original x
                last_pos_idx = x_pos[-1]
                pred_time = last_pos_idx + w
                trend_component = np.exp(a + b * pred_time)
                trend_component = max(0.0, float(trend_component))
            else:
                # Degenerate case (shouldn't happen with m_pos >= 3 and distinct x)
                trend_component = max(0.0, last_value)
        else:
            # Fallback: parent's damped linear trend
            x_mean = x.mean()
            y_mean = y.mean()
            ss_xx = np.sum((x - x_mean) ** 2)
            ss_xy = np.sum((x - x_mean) * (y - y_mean))

            if ss_xx > 0:
                b = ss_xy / ss_xx
            else:
                b = 0.0

            phi = 0.5
            damped_sum = phi * (1.0 - phi**w) / (1.0 - phi)
            trend_component = last_value + b * damped_sum
            trend_component = max(0.0, trend_component)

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
            sr = trend_component  # fallback

        sr = max(0.0, sr)

        # (c) Blend
        prediction = 0.5 * trend_component + 0.5 * sr
        prediction = max(0.0, prediction)

    elif n >= 2 and w > 4:
        # Annual analogue fallback: find row closest to target_end_date - 364 days
        analogue_date = target_end_date - pd.Timedelta(days=364)
        idx = (df["date"] - analogue_date).abs().idxmin()
        prediction = float(df["admissions"].iloc[idx])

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