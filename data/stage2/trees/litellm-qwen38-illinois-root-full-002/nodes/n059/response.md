

```python
"""
Local seasonal trend for long-lag forecasting.

Mechanism:
  - Compute target_lag_days from last observation date to target_end_date.
  - If target_lag_days <= 14:
    - Take the last min(4, n_rows) observations.
    - If n_rows >= 3, fit OLS linear regression (x = 0..n-1, y = admissions).
    - Extrapolate to x = n (one step beyond last observation).
    - prediction = max(0, intercept + slope * n).
    - If n_rows < 3, fall back to the last observed value.
  - If target_lag_days > 14:
    - Compute seasonal_target = target_end_date - 365 days.
    - Find all rows where abs(date - seasonal_target) <= 35 days.
    - If count >= 2: fit OLS linear regression with x = (date - seasonal_target).days,
      evaluate at x=0 to get prediction. Clamp to max(0, prediction).
    - If count == 1: use that single observation's value.
    - If count == 0: fall back to same-month median (months target_month-1, target_month,
      target_month+1); if still empty, use overall median.
  - Fallback: if all admissions are zero, prediction = 0.0.

Applicability:
  - A single seasonal point is a noisy estimate of last year's epidemic level at the
    target time. Fitting a local linear trend to all observations within 35 days of
    (target_end_date - 365) captures the trajectory of last year's epidemic around
    that date, providing a more robust and directionally informed estimate.
  - Expected to reduce MAE on the 7 long-lag origins (161-203 days) where no recent
    data is available for extrapolation.

Deviation from parent:
  - For long-lag origins, replaced the single closest observation (or mean of 3
    nearest) with a local OLS trend over all observations within ±35 days of the
    seasonal target date. This captures the epidemic trajectory (rising/falling)
    rather than relying on a single noisy point.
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
                # Local seasonal trend
                seasonal_target = target_end_date - pd.Timedelta(days=365)
                date_diffs = (df["date"] - seasonal_target).abs()
                mask = date_diffs <= pd.Timedelta(days=35)
                count = int(mask.sum())

                if count >= 2:
                    subset = df.loc[mask]
                    x = (subset["date"] - seasonal_target).dt.days.values.astype(float)
                    y = subset["admissions"].values.astype(float)
                    # OLS: y = intercept + slope * x, evaluate at x=0
                    slope, intercept = np.polyfit(x, y, 1)
                    prediction = float(intercept)  # value at x=0
                    prediction = max(0.0, prediction)
                elif count == 1:
                    prediction = float(df.loc[mask, "admissions"].iloc[0])
                else:
                    # Fall back to same-month median
                    target_month = target_end_date.month
                    months_in_range = {
                        ((target_month - 1) % 12) + 1,
                        target_month,
                        ((target_month + 1) % 12) + 1,
                    }
                    month_mask = df["date"].dt.month.isin(months_in_range)
                    if month_mask.sum() > 0:
                        prediction = float(df.loc[month_mask, "admissions"].median())
                    else:
                        prediction = float(df["admissions"].median())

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