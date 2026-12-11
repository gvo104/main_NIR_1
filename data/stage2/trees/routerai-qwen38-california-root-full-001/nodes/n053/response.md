```python
"""
Seasonal-persistence convex blend for long-lag origins in weekly CA influenza hospital admissions.

Mechanism:
- Compute gap_days = (target_end_date - last_observation_date).days
- If gap_days <= 28: use persistence (last observation's admissions value)
- If gap_days > 28:
  1. Compute seasonal_baseline: cand = target_end_date - 364 days.
     Find all history rows with |date - cand| <= 14 days.
     - If count >= 1: seasonal_baseline = median of those admissions
     - If count == 0: expand to ±28 days; if still 0, use overall median
  2. last_val = last observation's admissions
  3. prediction = 0.75 * seasonal_baseline + 0.25 * last_val
  4. Clamp to max(0, prediction). Ensure finite.

Rationale: For long-lag origins (gap > 28 days), the prior-year seasonal value captures
the expected level for that time of year, while the last observation reflects the current
season's absolute intensity. A 75/25 convex blend hedges between the two signals,
reducing variance when the prior-year value is an outlier relative to the current
season's trajectory. This is simpler and more robust than ratio-based scaling, which
can produce extreme values when the denominator is small or the ratio hits bounds.

No material deviation from the planner direction.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_obs_date = df.iloc[-1]["date"]
        last_obs_val = float(df.iloc[-1]["admissions"])
        gap_days = (target_end_date - last_obs_date).days

        if gap_days <= 28:
            # Persistence: use last observation
            prediction = last_obs_val
        else:
            # Step 1: Compute seasonal baseline
            cand = target_end_date - pd.Timedelta(days=364)
            diff = (df["date"] - cand).abs()
            mask_14 = diff <= pd.Timedelta(days=14)
            candidates = df[mask_14]

            if len(candidates) >= 1:
                seasonal_baseline = float(candidates["admissions"].median())
            else:
                # Fallback: median of rows within 28 days of cand
                mask_28 = diff <= pd.Timedelta(days=28)
                if mask_28.any():
                    seasonal_baseline = float(df.loc[mask_28, "admissions"].median())
                else:
                    # Fallback: overall median
                    seasonal_baseline = float(df["admissions"].median())

            # Step 2: last_val
            last_val = last_obs_val

            # Step 3: Convex blend
            prediction = 0.75 * seasonal_baseline + 0.25 * last_val

            # Step 4: Clamp
            prediction = max(0.0, prediction)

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