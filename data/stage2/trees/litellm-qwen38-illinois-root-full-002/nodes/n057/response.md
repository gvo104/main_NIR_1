

```python
"""
Seasonal window mean for long-lag origins with damped trend for short lags.

Mechanism:
  - Compute target_lag_days = (target_end_date - last_obs_date).days.
  - If target_lag_days <= 14:
      Damped trend-corrected persistence: prediction = last_obs + 0.5*(last_obs - prev_obs),
      clipped to [0, inf].
  - If target_lag_days > 14:
      Seasonal window mean:
        - If n_rows >= 53: compute target_minus_1yr = target_end_date - 365 days.
          Find all observations with |date - target_minus_1yr| <= 21 days.
          If count >= 2: prediction = mean of those observations.
          If count == 1: prediction = that single observation.
          If count == 0: mean of 3 nearest observations to target_minus_1yr.
        - If n_rows < 53: median of observations in the same calendar month ±1.
  - Fallback to 0.0 if history is empty.

Applicability:
  - For short-lag origins (≤14 days, ~28/35 origins), the damped trend captures
    recent momentum without over-extrapolating.
  - For long-lag origins (>14 days, ~7/35 origins), the last observation is stale
    (5-6 months). Instead of using a single seasonal analogue point, we average
    all observations within a ±21-day window around the seasonal target date.
    This reduces variance from a single noisy week while staying in the same
    seasonal phase (flu season values in a 3-week window are typically similar).

Deviation from parent:
  - The parent used a single closest observation (within ±14 days) for long-lag
    origins. This direction widens the window to ±21 days and averages all
    qualifying observations, providing a more robust seasonal level estimate.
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
            # Damped trend-corrected persistence
            if n_rows >= 2:
                last_obs = float(df["admissions"].iloc[-1])
                prev_obs = float(df["admissions"].iloc[-2])
                d = last_obs - prev_obs
                prediction = last_obs + 0.5 * d
            else:
                prediction = float(df["admissions"].iloc[-1])
        else:
            # Seasonal analogue with window mean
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
                # Main mechanism: window mean around target_end_date - 365 days
                target_minus_1yr = target_end_date - pd.Timedelta(days=365)
                window = pd.Timedelta(days=21)

                # Find all observations within ±21 days of target_minus_1yr
                mask = (df["date"] - target_minus_1yr).abs() <= window
                window_indices = df.index[mask]

                if len(window_indices) >= 2:
                    prediction = float(df.loc[window_indices, "admissions"].mean())
                elif len(window_indices) == 1:
                    prediction = float(df.loc[window_indices[0], "admissions"])
                else:
                    # No observation within ±21 days: mean of 3 nearest
                    date_diffs = (df["date"] - target_minus_1yr).abs()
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