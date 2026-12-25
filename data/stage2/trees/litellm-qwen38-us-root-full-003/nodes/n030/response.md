

```python
#!/usr/bin/env python3
"""
Short-lag blend of seasonal ratio and target analogue for weekly US influenza
hospital admissions.

Mechanism:
- Short-lag regime (gap_days <= 28):
  1. Compute last_obs_date and last_obs_admissions from the final history row.
  2. Find obs_a = closest row to (target_end_date - 364 days), valid if within 28 days.
  3. Find obs_b = closest row to (last_obs_date - 364 days), valid if within 28 days.
  4. If obs_a and obs_b are valid and obs_b_admissions > 0:
       ratio_pred = last_obs_admissions * obs_a_admissions / obs_b_admissions
     Otherwise:
       ratio_pred = last_obs_admissions
  5. If obs_a is valid and obs_a_admissions > 0:
       prediction = 0.5 * ratio_pred + 0.5 * obs_a_admissions
     Otherwise:
       prediction = ratio_pred

- Long-lag regime (gap_days > 28): Use the annual analogue directly.
    obs_c = observation closest to (target_end_date - 364 days)
    prediction = obs_c_admissions (if within 28 days, else 0.0)

Applicability: Blending the ratio-adjusted forecast with the last year's
target-week value reduces single-week ratio variance while preserving seasonal
adjustment. This is especially helpful when the current anchor or denominator
is an outlier relative to last year.

Deviation from parent: The parent uses only the ratio prediction in the
short-lag branch. This version blends 50/50 with the target analogue (obs_a)
when available, reducing variance from noisy single-week ratios.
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

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    n = len(history)

    if n == 0:
        prediction = 0.0
    elif n == 1:
        prediction = float(history["admissions"].iloc[0])
    else:
        last_obs_date = history["date"].iloc[-1]
        last_obs_admissions = float(history["admissions"].iloc[-1])
        gap_days = (target_end_date - last_obs_date).days

        if gap_days > 28:
            # Long-lag: annual analogue
            target_last_year = target_end_date - pd.Timedelta(days=364)
            diffs = (history["date"] - target_last_year).abs()
            idx = diffs.idxmin()
            min_diff = diffs.iloc[idx]

            if min_diff <= pd.Timedelta(days=28):
                prediction = float(history["admissions"].iloc[idx])
            else:
                prediction = 0.0
        else:
            # Short-lag: blend of seasonal ratio and target analogue
            target_analogue_date = target_end_date - pd.Timedelta(days=364)
            last_obs_analogue_date = last_obs_date - pd.Timedelta(days=364)

            # Find obs_a: closest to target_analogue_date
            diffs_a = (history["date"] - target_analogue_date).abs()
            idx_a = diffs_a.idxmin()
            min_diff_a = diffs_a.iloc[idx_a]
            obs_a_valid = min_diff_a <= pd.Timedelta(days=28)
            obs_a_admissions = float(history["admissions"].iloc[idx_a])

            # Find obs_b: closest to last_obs_analogue_date
            diffs_b = (history["date"] - last_obs_analogue_date).abs()
            idx_b = diffs_b.idxmin()
            min_diff_b = diffs_b.iloc[idx_b]
            obs_b_valid = min_diff_b <= pd.Timedelta(days=28)
            obs_b_admissions = float(history["admissions"].iloc[idx_b])

            # Compute ratio prediction
            if obs_a_valid and obs_b_valid and obs_b_admissions > 0:
                ratio_pred = last_obs_admissions * obs_a_admissions / obs_b_admissions
            else:
                ratio_pred = last_obs_admissions

            # Blend with target analogue if available
            if obs_a_valid and obs_a_admissions > 0:
                prediction = 0.5 * ratio_pred + 0.5 * obs_a_admissions
            else:
                prediction = ratio_pred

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