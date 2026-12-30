

```python
"""
Linear trend extrapolation for short-lag, seasonal analogue for long-lag.

Mechanism:
  - Compute target_lag_days = (target_end_date - last_obs_date).days.
  - If target_lag_days <= 14 (short-lag, ~28/35 origins):
    Take last min(6, n_rows) observations. If n_rows >= 4, fit OLS y = a + b*x
    where x = [0, 1, ..., k-1] (k = number of points used); extrapolate to x = k
    (one week after last observation); prediction = max(0, a + b*k).
    If n_rows < 4: prediction = last_obs.
  - If target_lag_days > 14 (long-lag, ~7/35 origins):
    Seasonal analogue logic from parent (unchanged):
    - If n_rows < 53: median of observations in same calendar month ±1.
    - Otherwise: find observation closest to (target_end_date - 365 days) within ±14 days;
      if found use its value, else mean of 3 nearest.
  - Clip to [0, inf]. Fallback to 0.0 if history empty.

Applicability:
  - During epidemic growth or decline phases, recent observations show a consistent
    linear trend. A 1-week OLS extrapolation directly captures current epidemic
    momentum without relying on last year's potentially different seasonal shape.
  - The long-lag branch (when the last observation is more than 2 weeks before the
    target) uses the seasonal analogue since there is too much uncertainty for
    trend extrapolation over the gap.

Deviation from parent:
  - Replaces the seasonally-scaled ratio method in the short-lag branch with a
    1-week OLS linear extrapolation on the most recent observations. This captures
    immediate epidemic momentum rather than projecting along last year's trajectory.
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
        last_obs = float(df["admissions"].iloc[-1])
        target_lag_days = (target_end_date - last_obs_date).days

        if target_lag_days <= 14:
            # Linear trend extrapolation (short-lag)
            k = min(6, n_rows)
            if n_rows >= 4:
                # Take the last k observations
                y = df["admissions"].iloc[-k:].values.astype(float)
                x = np.arange(k, dtype=float)

                # Closed-form OLS: y = a + b*x
                x_mean = x.mean()
                y_mean = y.mean()
                Sxx = np.sum((x - x_mean) ** 2)
                Sxy = np.sum((x - x_mean) * (y - y_mean))

                if Sxx > 0:
                    b = Sxy / Sxx
                    a = y_mean - b * x_mean
                    # Extrapolate to x = k (one week after last observation)
                    prediction = a + b * k
                else:
                    # All x values are the same (shouldn't happen with k >= 4)
                    prediction = last_obs
            else:
                # Not enough points for a meaningful linear fit
                prediction = last_obs

        else:
            # Long-lag: seasonal analogue (unchanged from parent)
            if n_rows < 53:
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