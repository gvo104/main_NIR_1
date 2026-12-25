

```python
#!/usr/bin/env python3
"""
Ratio-confidence gated seasonal anchor for weekly US influenza hospital admissions.

Mechanism:
- Short-lag regime (gap_days <= 28): Gated seasonal anchor.
  (1) target_analogue_date = target_end_date - 364 days
  (2) comparable_date = last_obs_date - 364 days
  (3) A = admissions at history date closest to target_analogue_date
  (4) B = admissions at history date closest to comparable_date
  (5) a_dist = |A_date - target_analogue_date|.days; b_dist = |B_date - comparable_date|.days
  (6) If a_dist > 21 or b_dist > 21: prediction = last_value (persistence fallback)
  (7) If B <= 0 or not finite: prediction = last_value
  (8) ratio = last_value / B
      If 0.7 <= ratio <= 1.3: prediction = A * clip(ratio, 0.3, 3.0)
      Else: prediction = last_value
  (9) If A <= 0 or not finite: prediction = last_value
  (10) Clamp to >= 0

- Long-lag regime (gap_days > 28): Seasonal ratio scaling (unchanged from parent).
  (1) A = admission closest to target_end_date - 364 days
  (2) B = admission closest to last_obs_date - 364 days
  (3) If B > 0: prediction = A * (last_value / B)
  (4) If B == 0: prediction = A
  (5) Clamp to non-negative

Key deviation from parent (n016): The short-lag branch now gates the seasonal anchor
on ratio confidence. The parent used a wide distance threshold (84 days) and a wide
ratio clip [0.5, 2.0] without checking whether the current/prior-year ratio was
reasonably close to 1. This caused the anchor to amplify noise when seasons differed
in intensity. The new gate (distance <= 21 days AND ratio in [0.7, 1.3]) ensures the
anchor only activates when the prior-year analogue is both temporally close and
seasonally comparable, falling back to persistence otherwise.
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
            # Long-lag: Seasonal ratio scaling (unchanged from parent)
            target_last_year = target_end_date - pd.Timedelta(days=364)
            diffs_a = (history["date"] - target_last_year).abs()
            idx_a = diffs_a.idxmin()
            A = float(history["admissions"].iloc[idx_a])

            last_obs_last_year = last_obs_date - pd.Timedelta(days=364)
            diffs_b = (history["date"] - last_obs_last_year).abs()
            idx_b = diffs_b.idxmin()
            B = float(history["admissions"].iloc[idx_b])

            if B > 0:
                ratio = last_obs_value / B
                prediction = A * ratio
            else:
                prediction = A

            prediction = max(0.0, prediction)
        else:
            # Short-lag: Ratio-confidence gated seasonal anchor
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

            # Check if closest dates are within 21 days of their anchors
            a_dist = abs((A_date - target_analogue_date).days)
            b_dist = abs((B_date - comparable_date).days)

            if a_dist > 21 or b_dist > 21:
                # Persistence fallback: analogue dates too far away
                prediction = last_obs_value
            elif B <= 0 or not np.isfinite(B):
                # Cannot compute meaningful ratio
                prediction = last_obs_value
            else:
                ratio = last_obs_value / B
                if 0.7 <= ratio <= 1.3:
                    # Ratio is confident: use seasonal anchor
                    if A > 0 and np.isfinite(A):
                        ratio_clipped = float(np.clip(ratio, 0.3, 3.0))
                        prediction = A * ratio_clipped
                    else:
                        prediction = last_obs_value
                else:
                    # Ratio too extreme: seasons not comparable, use persistence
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