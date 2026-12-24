

```python
#!/usr/bin/env python3
"""
Seasonal-scaled blend for short-lag origins in weekly US influenza hospital admissions.

Mechanism:
- Compute w = (target_end_date - last_obs_date).days / 7.0.
- If w <= 4 and n >= 2:
  (a) Compute damped_trend: OLS on last min(6, n) observations, phi=0.5,
      damped_sum = phi*(1-phi**w)/(1-phi), pred = last_value + b*damped_sum.
  (b) Compute analogue_target_date = target_end_date - 364 days.
      Find the row in history closest to analogue_target_date; call its value py_target.
  (c) Compute ref_date = last_obs_date - 364 days.
      Find the row closest to ref_date; call its value py_ref.
  (d) If py_ref > 0: ratio = last_value / py_ref; seasonal_pred = py_target * ratio.
      Else: seasonal_pred = py_target.
  (e) Blend: prediction = 0.5 * damped_trend + 0.5 * seasonal_pred.
  (f) Clip to >= 0.
  Fallback: if no row exists within 28 days of analogue_target_date or ref_date,
  skip the seasonal component and use damped_trend only.
- If w > 4 and n >= 2: distance-weighted annual analogue (unchanged from parent).
- If n == 1: use that single value.
- If n == 0: prediction = 0.0.

Deviation from parent: The short-lag branch (w <= 4) now blends the damped trend
with a prior-year seasonal analogue scaled by the current-to-prior-year intensity
ratio at the last observation date. This captures the seasonal shape during onset
weeks where the damped trend underpredicts because it extrapolates a linear slope
without knowing where in the seasonal curve the target falls. The ratio provides
a stable year-to-year magnitude adjustment.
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
        # Damped trend on last min(6, n) observations
        m = min(6, n)
        y = df["admissions"].iloc[-m:].values.astype(float)
        x = np.arange(m, dtype=float)

        # OLS: y = a + b*x
        x_mean = x.mean()
        y_mean = y.mean()
        ss_xx = np.sum((x - x_mean) ** 2)
        ss_xy = np.sum((x - x_mean) * (y - y_mean))

        b = ss_xy / ss_xx

        # Damped sum: sum of phi^i for i=1..w (continuous approximation)
        phi = 0.5
        damped_sum = phi * (1.0 - phi**w) / (1.0 - phi)

        last_value = float(y[-1])
        damped_trend = last_value + b * damped_sum
        damped_trend = max(0.0, damped_trend)

        # Seasonal analogue component
        analogue_target_date = target_end_date - pd.Timedelta(days=364)
        ref_date = last_obs_date - pd.Timedelta(days=364)

        # Find closest row to analogue_target_date
        dists_target = (df["date"] - analogue_target_date).abs().dt.days
        idx_target = dists_target.idxmin()
        min_dist_target = int(dists_target.iloc[idx_target])

        # Find closest row to ref_date
        dists_ref = (df["date"] - ref_date).abs().dt.days
        idx_ref = dists_ref.idxmin()
        min_dist_ref = int(dists_ref.iloc[idx_ref])

        # Check if both analogue dates are within 28 days of an observed row
        if min_dist_target <= 28 and min_dist_ref <= 28:
            py_target = float(df["admissions"].iloc[idx_target])
            py_ref = float(df["admissions"].iloc[idx_ref])

            if py_ref > 0:
                ratio = last_value / py_ref
                seasonal_pred = py_target * ratio
            else:
                seasonal_pred = py_target

            prediction = 0.5 * damped_trend + 0.5 * seasonal_pred
            prediction = max(0.0, prediction)
        else:
            # Fallback: use damped trend only
            prediction = damped_trend

    elif n >= 2 and w > 4:
        # Distance-weighted annual analogue (unchanged from parent)
        analogue_date = target_end_date - pd.Timedelta(days=364)
        idx = (df["date"] - analogue_date).abs().idxmin()

        # Take the row at idx plus one before and one after (if they exist)
        lo = max(0, idx - 1)
        hi = min(n - 1, idx + 1)

        candidate_dates = df["date"].iloc[lo:hi + 1]
        candidate_admissions = df["admissions"].iloc[lo:hi + 1].values.astype(float)

        # Compute inverse-distance weights
        dists = (candidate_dates - analogue_date).abs().dt.days
        weights = 1.0 / (1.0 + dists / 7.0)

        sum_weights = float(np.sum(weights))
        if sum_weights > 0 and np.isfinite(sum_weights):
            prediction = float(np.sum(weights * candidate_admissions) / sum_weights)
        else:
            prediction = float(candidate_admissions[idx - lo])

        prediction = max(0.0, prediction)

    elif n == 1:
        # Naive fallback: single observation
        prediction = float(df["admissions"].iloc[0])

    else:
        # No data available
        prediction = 0.0

    # Ensure finite
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```