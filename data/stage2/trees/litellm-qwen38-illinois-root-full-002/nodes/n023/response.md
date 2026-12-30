

```python
"""
Near-exact long-lag seasonal anchor with momentum-adjusted persistence for short-lag origins.

Mechanism:
  - Compute lag_days = (target_end_date - last_observation_date).days.
  - If lag_days <= 28 (short-lag):
      Momentum-adjusted persistence: last_value + 0.3 * (last_value - previous_value)
      if n_rows >= 2, else last_value.
  - If lag_days > 28 (long-lag):
      If n_rows < 53: month-median fallback (target month ± 1 month, else overall median).
      Otherwise: compute absolute date differences to target_end_date - 365 days.
        - If the closest observation is within 7 days, predict that single observation
          (near-exact seasonal anchor).
        - Otherwise, predict the median of the up-to-three nearest observations.
  - If history is empty: predict 0.

Key improvement over parent:
  The parent used a ±14-day window and the mean of 3 nearest as fallback.
  This version tightens the anchor to ±7 days (preserving exact matches more reliably)
  and uses median instead of mean for the 3-nearest fallback (more robust to outliers).

Applicability:
  - Short-lag origins (lag <= 28 days): momentum tracks the current seasonal ramp.
  - Long-lag origins (lag > 28 days): the near-exact anchor exploits the fact that
    a previous-year observation only a few days from the target is a near-exact
    seasonal analogue, reducing MAE on the seven long-lag validation origins.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    if n_rows == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28:
            # Short-lag: momentum-adjusted persistence
            if n_rows >= 2:
                last_value = float(df["admissions"].iloc[-1])
                prev_value = float(df["admissions"].iloc[-2])
                prediction = last_value + 0.3 * (last_value - prev_value)
            else:
                prediction = float(df["admissions"].iloc[-1])
        else:
            # Long-lag: seasonal anchor
            if n_rows < 53:
                # Fallback: median of observations in target month ± 1 month
                target_month = target_end_date.month
                months_in_range = {
                    ((target_month - 1) % 12) + 1,
                    target_month,
                    ((target_month + 1) % 12) + 1,
                }
                mask = df["date"].dt.month.isin(months_in_range)
                if mask.sum() > 0:
                    prediction = float(df.loc[mask, "admissions"].median())
                else:
                    prediction = float(df["admissions"].median())
            else:
                # Main mechanism: near-exact seasonal anchor
                target_minus_1yr = target_end_date - pd.Timedelta(days=365)

                # Compute absolute date differences to the 1-year-prior target
                date_diffs = (df["date"] - target_minus_1yr).abs()
                closest_idx = date_diffs.idxmin()
                closest_diff = date_diffs[closest_idx]

                if closest_diff <= pd.Timedelta(days=7):
                    # Near-exact anchor: within 7 days, use that single observation
                    prediction = float(df.loc[closest_idx, "admissions"])
                else:
                    # No observation within 7 days: median of up-to-three nearest
                    n_nearest = min(3, n_rows)
                    nearest_indices = date_diffs.nsmallest(n_nearest).index
                    prediction = float(df.loc[nearest_indices, "admissions"].median())

    # Ensure finite and nonnegative
    if not np.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```