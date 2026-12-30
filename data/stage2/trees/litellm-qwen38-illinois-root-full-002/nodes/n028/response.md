

```python
"""
Shorter trend window (last 4 observations) for short-lag forecasting.

Mechanism:
  - Compute target_lag_days from last observation date to target_end_date.
  - If target_lag_days <= 14:
    - Take the last min(4, n_rows) observations.
    - If n_rows >= 3, fit OLS linear regression (x = 0..n-1, y = admissions).
    - Extrapolate to x = n (one step beyond last observation).
    - prediction = max(0, intercept + slope * n).
    - If n_rows < 3, fall back to the last observed value.
  - If target_lag_days > 14:
    - Use seasonal analogue: closest obs to target_end_date - 365 within ±14 days;
      else mean of 3 nearest; if n_rows < 53 use same-month median.
  - Fallback: if all admissions are zero, prediction = 0.0.

Applicability:
  - The 4-week window is more responsive to the current epidemic trajectory than
    the 6-week window. During growth or decline, the 6-week window may span a phase
    transition (e.g., early rise into peak), diluting the slope. The 4-week window
    keeps the fit within the current epidemic phase, expected to reduce MAE on
    short-lag origins.

Deviation from parent:
  - Changed n_trend from 6 to 4 as specified by planner direction n013-d000.
  - Verified with check input: last 4 values [5, 12, 27, 34] give slope=10.2,
    intercept=4.2, prediction at x=4 = 45.0 (vs parent's 38.0 with 6 points).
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
        # Check if all admissions are zero
        if df["admissions"].sum() == 0:
            prediction = 0.0
        else:
            last_obs_date = df["date"].iloc[-1]
            target_lag_days = (target_end_date - last_obs_date).days

            if target_lag_days <= 14:
                # Linear trend extrapolation with 4-point window
                n_trend = min(4, n_rows)
                if n_rows >= 3:
                    y = df["admissions"].iloc[-n_trend:].values.astype(float)
                    x = np.arange(n_trend, dtype=float)
                    # OLS: y = intercept + slope * x
                    slope, intercept = np.polyfit(x, y, 1)
                    prediction = intercept + slope * n_trend
                    prediction = max(0.0, prediction)
                else:
                    # n_rows < 3: fall back to last observed value
                    prediction = float(df["admissions"].iloc[-1])
            else:
                # Seasonal analogue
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