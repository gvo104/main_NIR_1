

```python
"""
Multi-year seasonal pool for long lags with quadratic trend for short lags.

Mechanism:
  - Compute target_lag_days from last observation date to target_end_date.
  - If target_lag_days <= 14 (short-lag branch):
    - Same as parent: quadratic trend extrapolation with safety checks.
  - If target_lag_days > 14 (long-lag branch):
    - For k = 1, 2, 3, ...: compute anchor_k = target_end_date - 365*k days.
    - Collect all observations whose date falls within [anchor_k - 14 days, anchor_k + 14 days].
    - Stop when anchor_k is before the first date in history (minus 14-day buffer).
    - If the pooled set is non-empty: prediction = mean of pooled admissions.
    - Fallback: if pooled set is empty, use same-month median of all history.
  - If all admissions are zero, prediction = 0.0.
  - Ensure finite and nonnegative.

Applicability:
  - For long-lag origins (lag > 14 days), pooling across multiple years'
    seasonal analogues reduces variance compared to using a single nearest
    observation. This is especially beneficial when a single year's value
    is an outlier.
  - For the check case (target_lag_days=203), the pool includes 2023-11-18 (72)
    from k=1 and 2022-November observations from k=2, yielding a mean of >=2
    values from different years.

Deviation from parent:
  - The parent used the single closest observation to target_end_date - 365
    (or mean of 3 nearest if >14 days away). This implementation pools ALL
    observations within +/-14 days of each yearly anchor, using more seasonal
    information and reducing sensitivity to any single year's outlier.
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
                # Short-lag: Trend extrapolation (same as parent)
                n_trend = min(6, n_rows)
                if n_rows >= 5:
                    y = df["admissions"].iloc[-n_trend:].values.astype(float)
                    x = np.arange(n_trend, dtype=float)
                    coeffs = np.polyfit(x, y, 2)
                    prediction_quad = (
                        coeffs[0] * n_trend**2 + coeffs[1] * n_trend + coeffs[2]
                    )

                    if prediction_quad < 0 or prediction_quad > 3 * y[-1]:
                        slope, intercept = np.polyfit(x, y, 1)
                        prediction = intercept + slope * n_trend
                        prediction = max(0.0, prediction)
                    else:
                        prediction = prediction_quad
                elif n_rows >= 3:
                    y = df["admissions"].iloc[-n_trend:].values.astype(float)
                    x = np.arange(n_trend, dtype=float)
                    slope, intercept = np.polyfit(x, y, 1)
                    prediction = intercept + slope * n_trend
                    prediction = max(0.0, prediction)
                else:
                    prediction = float(df["admissions"].iloc[-1])
            else:
                # Long-lag: Multi-year seasonal pool
                first_date = df["date"].iloc[0]
                pooled_values = []

                k = 1
                while True:
                    anchor_k = target_end_date - pd.Timedelta(days=365 * k)
                    # Stop when anchor is before the first date in history (with buffer)
                    if anchor_k < first_date - pd.Timedelta(days=14):
                        break
                    # Collect observations within +/-14 days of anchor_k
                    lower = anchor_k - pd.Timedelta(days=14)
                    upper = anchor_k + pd.Timedelta(days=14)
                    mask = (df["date"] >= lower) & (df["date"] <= upper)
                    pooled_values.extend(df.loc[mask, "admissions"].tolist())
                    k += 1

                if pooled_values:
                    prediction = float(np.mean(pooled_values))
                else:
                    # Fallback: same-month median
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