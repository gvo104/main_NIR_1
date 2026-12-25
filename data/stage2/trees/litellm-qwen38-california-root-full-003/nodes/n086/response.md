

```python
"""
Short-lag seasonal-anomaly correction for weekly California influenza hospital admissions.

Mechanism:
- Compute anchor A as the admissions value at the date closest to target_end_date - 364d
  (if within 21 days).
- For short-lag origins (target_lag_days <= 14) with sufficient history (n >= 104):
  For the last up to 12 history rows, pair each date d with the closest history date
  to d - 364d (within 10 days). Compute deviations y[d] - y[prior].
  Let D = median of kept deviations (0 if none).
  Prediction = A + D if A is finite, else median(y[-12:]) + D.
- For all other origins: use A if finite, else mean(y) if n > 0, else 0.
- Clip to >= 0; replace nonfinite with mean(y) if n > 0 else 0.

Rationale:
During seasonal onset or offset, recent observations systematically deviate from
last year's same-period values. The median recent 52-week deviation captures the
current-season intensity shift, correcting the seasonal anchor which may be too
high (onset) or too low (offset). This improves short-lag MAE by adapting to
week-to-week anomaly shifts that a pure seasonal anchor cannot capture.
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

    dates = pd.DatetimeIndex(df["date"].values)
    y = df["admissions"].values.astype(float)
    n = len(df)

    last_date = dates[-1]
    target_lag_days = (target_end_date - last_date).days

    # Compute anchor A: admissions at date closest to target_end_date - 364d, if within 21d
    target_minus_52w = target_end_date - pd.Timedelta(days=364)
    date_diffs = np.abs((dates - target_minus_52w).days).values
    idx_a = int(np.argmin(date_diffs))
    if date_diffs[idx_a] <= 21:
        A = float(y[idx_a])
    else:
        A = None

    # Decision branch
    if target_lag_days <= 14 and n >= 104:
        # Seasonal-anomaly correction branch
        n_recent = min(12, n)
        recent_indices = range(n - n_recent, n)

        deviations = []
        for i in recent_indices:
            d = dates[i]
            target_prior = d - pd.Timedelta(days=364)
            diffs = np.abs((dates - target_prior).days).values
            idx_p = int(np.argmin(diffs))
            if diffs[idx_p] <= 10:
                dev = y[i] - y[idx_p]
                if np.isfinite(dev):
                    deviations.append(dev)

        if deviations:
            D = float(np.median(deviations))
        else:
            D = 0.0

        if A is not None:
            prediction = A + D
        else:
            if n > 0:
                prediction = float(np.median(y[-12:])) + D
            else:
                prediction = 0.0
    else:
        # Long-lag or insufficient history: seasonal anchor or mean
        if A is not None:
            prediction = A
        else:
            if n > 0:
                prediction = float(np.mean(y))
            else:
                prediction = 0.0

    # Clip to nonnegative
    prediction = max(0.0, prediction)

    # Safety: ensure finite
    if not np.isfinite(prediction):
        if n > 0:
            prediction = float(np.mean(y))
        else:
            prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```