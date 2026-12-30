

```python
"""
Momentum-adjusted persistence for short-lag with seasonal-naive long-lag fallback.

Mechanism:
  - Compute target_lag_days = (target_end_date - last_observation_date).days.
  - If target_lag_days <= 28 and n_rows >= 2:
      prediction = last_value + 0.3 * (last_value - prev_value)
  - If target_lag_days <= 28 and n_rows < 2:
      prediction = last_value (pure persistence).
  - If target_lag_days > 28:
      Seasonal naive: find observation closest to target_end_date - 365 days
      within ±14 days. Fallback to mean of 3 nearest, then month-median.
  - If history is empty: prediction = 0.
  - Clip to nonnegative.

Rationale:
  The 1-week momentum term (0.3 × last change) captures the immediate seasonal
  trend more reliably than the prior-year ratio, which becomes noisy when the
  current season level diverges from last year. n010 (momentum-adjusted
  persistence) achieved MAE 244.81 while the parent n022 (damped seasonal-ratio)
  achieved 267.30, a 22.5-point degradation isolated to the short-lag branch
  where the ratio replaced the momentum term.

Applicability:
  - Short-lag origins (lag <= 28 days): momentum-adjusted persistence leverages
    the most recent week-over-week change.
  - Long-lag origins (lag > 28 days): seasonal naive leverages annual periodicity.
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

        if target_lag_days <= 28:
            # Short-lag branch: momentum-adjusted persistence
            last_value = float(df["admissions"].iloc[-1])

            if n_rows >= 2:
                prev_value = float(df["admissions"].iloc[-2])
                prediction = last_value + 0.3 * (last_value - prev_value)
            else:
                # Only 1 row: pure persistence
                prediction = last_value
        else:
            # Long-lag: seasonal naive
            if n_rows < 53:
                # Fallback: median of observations in same calendar month ±1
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
                # Main mechanism: annual analogue
                target_minus_1yr = target_end_date - pd.Timedelta(days=365)

                date_diffs = (df["date"] - target_minus_1yr).abs()
                closest_idx = date_diffs.idxmin()
                closest_diff = date_diffs[closest_idx]

                if closest_diff <= pd.Timedelta(days=14):
                    prediction = float(df.loc[closest_idx, "admissions"])
                else:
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