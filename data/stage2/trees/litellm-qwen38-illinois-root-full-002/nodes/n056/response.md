

```python
"""
OLS linear trend extrapolation for short lags with seasonal fallback.

Mechanism:
  - Compute target_lag_days = (target_end_date - last_obs_date).days.
  - If target_lag_days <= 14:
      (1) Let n_use = min(6, n_rows). Take the last n_use observations.
      (2) If n_use >= 3: assign x = 0, 1, ..., n_use-1 to these observations.
          Fit OLS (numpy polyfit degree 1) to get slope and intercept.
          Let x_target = (target_end_date - date_of_first_used_obs).days / 7.0.
          prediction = intercept + slope * x_target.
      (3) If n_use < 3: prediction = last_obs (persistence fallback).
      (4) Clip to [0, inf].
  - Else (target_lag_days > 14): use seasonal analogue logic (same as parent):
      - If n_rows < 53: median of observations in the same calendar month ±1.
      - Otherwise: find the observation closest to (target_end_date - 365 days)
        within ±14 days; if found, use its value. If not, mean of 3 nearest.
  - Fallback to 0.0 if history is empty.

Applicability:
  - For short-lag origins (≤14 days, ~28/35 origins), a linear fit on the last
    6 observations captures the epidemic trend more robustly than a single
    2-point difference. During clear growth or decline phases, the multi-point
    fit reduces noise and extrapolates more accurately to the 2-week-ahead target.
  - For long-lag origins (>14 days, ~7/35 origins), the last observation is stale
    (5-6 months), so seasonal analogy provides a better estimate.

Deviation from parent:
  - The parent used damped trend correction (last_obs + 0.5*(last-prev)) for
    short lags. This direction replaces that with a full OLS linear regression
    on the last 6 observations, which better represents the ongoing trend by
    using more data points and reducing the impact of single-week noise.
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
            # OLS linear trend extrapolation on last 6 observations
            n_use = min(6, n_rows)
            if n_use >= 3:
                recent = df.iloc[-n_use:]
                y = recent["admissions"].values.astype(float)
                x = np.arange(n_use, dtype=float)
                # Fit degree-1 polynomial (OLS linear regression)
                coeffs = np.polyfit(x, y, 1)
                slope = coeffs[0]
                intercept = coeffs[1]
                # x_target in weeks from the first used observation
                date_of_first_used_obs = recent["date"].iloc[0]
                x_target = (target_end_date - date_of_first_used_obs).days / 7.0
                prediction = intercept + slope * x_target
            else:
                # Persistence fallback for very short history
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