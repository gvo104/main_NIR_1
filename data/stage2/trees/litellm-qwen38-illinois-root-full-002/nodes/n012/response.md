

```python
"""
Last-observation persistence with seasonal fallback.

Mechanism:
  - Compute target_lag_days = (target_end_date - last_obs_date).days.
  - If target_lag_days <= 14: prediction = last observed admissions (persistence).
    This captures the current epidemic state during trend phases.
  - Else: prediction = seasonal_analogue, computed as:
    - If n_rows < 53: median of observations in the same calendar month ±1.
    - Otherwise: find the observation closest to (target_end_date - 365 days)
      within ±14 days; if found, use its value. If not, mean of 3 nearest.
  - Clip to [0, inf]. Fallback to 0.0 if history is empty.

Applicability:
  - For short-lag origins (≤14 days, ~28/35 origins), the last observation is a
    strong signal of current epidemic state, especially during growth/decline.
  - For long-lag origins (>14 days, ~7/35 origins), the last observation is stale
    (5-6 months), so seasonal analogy provides a better estimate.

Deviation from parent:
  - The parent used a linear blend between recent_level (mean of last 4) and
    seasonal_analogue. This direction replaces the blend with a hard switch:
    pure persistence for short lags, pure seasonal for long lags.
  - The recent_level is replaced by the single last observation rather than
    a 4-week mean, which better captures trending behavior.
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
        target_lag_days = (target_end_date - last_obs_date).days

        if target_lag_days <= 14:
            # Persistence: use the last observed value directly
            prediction = float(df["admissions"].iloc[-1])
        else:
            # Seasonal analogue
            if n_rows < 53:
                # Fallback for short history: median of same calendar month ±1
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
                # Main mechanism: find observation closest to target_end_date - 365 days
                target_minus_1yr = target_end_date - pd.Timedelta(days=365)
                date_diffs = (df["date"] - target_minus_1yr).abs()
                closest_idx = date_diffs.idxmin()
                closest_diff = date_diffs[closest_idx]

                if closest_diff <= pd.Timedelta(days=14):
                    prediction = float(df.loc[closest_idx, "admissions"])
                else:
                    # No observation within ±14 days: mean of 3 nearest
                    n_nearest = min(3, n_rows)
                    nearest_indices = date_diffs.nsmallest(n_nearest).index
                    prediction = float(df.loc[nearest_indices, "admissions"].mean())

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