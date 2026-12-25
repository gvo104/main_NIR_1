

```python
#!/usr/bin/env python3
"""
Multi-week median ratio for long-lag forecasting of weekly US influenza hospital admissions.

Mechanism:
- Short-lag regime (target within 28 days of last observation): Seasonal anchor
  using calendar-aligned prior-year values (unchanged from parent).

- Long-lag regime (target > 28 days from last observation): Multi-week median ratio
  (1) target_analogue_date = target_end_date - 364 days
  (2) A = admissions at history date closest to target_analogue_date
  (3) If A <= 0 or not finite: prediction = last_value
  (4) W = min(8, n). For each of the last W rows (index n-W through n-1):
      a. d_i = history.date.iloc[i], v_i = history.admissions.iloc[i]
      b. Find the history row whose date is closest to d_i - 364 days.
         Let its value be p_i and distance dist_i (in days).
      c. If p_i > 0 and dist_i <= 21: record ratio_i = v_i / p_i
  (5) If >= 3 valid ratios: prediction = A * median(ratios)
  (6) If 1-2 valid ratios: prediction = A * mean(ratios)
  (7) If 0 valid ratios: prediction = A (if A > 0 and finite), else last_value
  (8) Clamp prediction to >= 0

Rationale: At 161-203 day lead times, the single-point ratio (last_value / B) is
high-variance because one week's admissions can be an outlier within the seasonal
tail. Replacing it with the median of weekly ratios over the last min(8, n) weeks
(each compared to its 364-day-prior counterpart) reduces ratio variance and
stabilizes the long-lag forecast.

No new dependencies beyond the parent. All calendar alignment uses actual dates.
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
    elif n < 3:
        prediction = float(history["admissions"].iloc[-1])
    else:
        last_obs_date = history["date"].iloc[-1]
        last_obs_value = float(history["admissions"].iloc[-1])
        gap_days = (target_end_date - last_obs_date).days

        if gap_days > 28:
            # Long-lag: Multi-week median ratio
            target_analogue_date = target_end_date - pd.Timedelta(days=364)
            diffs_a = (history["date"] - target_analogue_date).abs()
            idx_a = diffs_a.idxmin()
            A = float(history["admissions"].iloc[idx_a])

            if not np.isfinite(A) or A <= 0:
                prediction = last_obs_value
            else:
                W = min(8, n)
                ratios = []
                for i in range(n - W, n):
                    d_i = history["date"].iloc[i]
                    v_i = float(history["admissions"].iloc[i])
                    target_prior = d_i - pd.Timedelta(days=364)
                    diffs_prior = (history["date"] - target_prior).abs()
                    idx_prior = diffs_prior.idxmin()
                    p_i = float(history["admissions"].iloc[idx_prior])
                    dist_i = abs((history["date"].iloc[idx_prior] - target_prior).days)

                    if p_i > 0 and np.isfinite(p_i) and dist_i <= 21:
                        ratios.append(v_i / p_i)

                if len(ratios) >= 3:
                    median_ratio = float(np.median(ratios))
                    prediction = A * median_ratio
                elif len(ratios) >= 1:
                    mean_ratio = float(np.mean(ratios))
                    prediction = A * mean_ratio
                else:
                    prediction = A

            prediction = max(0.0, prediction)
        else:
            # Short-lag: Seasonal anchor (unchanged from parent)
            target_analogue_date = target_end_date - pd.Timedelta(days=364)
            comparable_date = last_obs_date - pd.Timedelta(days=364)

            # Find A: closest to target_analogue_date
            diffs_a = (history["date"] - target_analogue_date).abs()
            idx_a = diffs_a.idxmin()
            A_date = history["date"].iloc[idx_a]
            A = float(history["admissions"].iloc[idx_a])

            # Find B: closest to comparable_date
            diffs_b = (history["date"] - comparable_date).abs()
            idx_b = diffs_b.idxmin()
            B_date = history["date"].iloc[idx_b]
            B = float(history["admissions"].iloc[idx_b])

            # Check if closest dates are within 84 days of their anchors
            a_dist = abs((A_date - target_analogue_date).days)
            b_dist = abs((B_date - comparable_date).days)

            if a_dist > 84 or b_dist > 84:
                prediction = last_obs_value
            else:
                if B > 0 and np.isfinite(B):
                    ratio = last_obs_value / B
                    ratio = float(np.clip(ratio, 0.5, 2.0))
                    if A > 0 and np.isfinite(A):
                        prediction = A * ratio
                    else:
                        prediction = last_obs_value
                else:
                    if A > 0 and np.isfinite(A):
                        prediction = A
                    else:
                        prediction = last_obs_value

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