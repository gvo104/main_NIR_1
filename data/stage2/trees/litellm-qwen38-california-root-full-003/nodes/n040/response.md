

```python
"""
Harmonic regression for long-lag origins of weekly California influenza
hospital admissions.

Mechanism:
- Compute target_lag_days = (target_end_date - last_observed_date).days
- If target_lag_days <= 28: forecast = last observed admissions (persistence).
- If target_lag_days > 28:
  - If n >= 104 (at least 2 full years of weekly data): Fit harmonic regression
    y = b0 + b1*t + b2*sin(2*pi*t/52) + b3*cos(2*pi*t/52)
    where t = (date - first_date).days / 7 (week index from first observation).
    Use numpy lstsq on design matrix [1, t, sin, cos].
    Prediction = b0 + b1*target_t + b2*sin(2*pi*target_t/52) + b3*cos(2*pi*target_t/52).
  - If n < 104 or lstsq fails: Fall back to multi-year seasonal average
    (anchor at target_end_date - 364*k, collect within ±14 days, mean).
- Clip to nonnegative, ensure finite.

Rationale: The harmonic model uses all historical data to fit a smooth
seasonal curve, which is more robust than a narrow ±14-day window that
may capture atypical weeks. For long-lag origins where the last observation
is 4-5 months stale, the fitted seasonal cycle extrapolates to the target
date using the parametric annual pattern, reducing sensitivity to single-year
anomalies in the lookup window.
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

    last_observed_date = dates[-1]
    target_lag_days = (target_end_date - last_observed_date).days

    if target_lag_days <= 28:
        # Short lag: persistence (last observed value)
        prediction = float(y[-1])
    else:
        # Long lag: try harmonic regression first, fall back to seasonal average
        prediction = None

        if n >= 104:
            try:
                first_date = dates[0]
                t = (dates - first_date).days / 7.0
                target_t = (target_end_date - first_date).days / 7.0

                # Design matrix: [1, t, sin(2*pi*t/52), cos(2*pi*t/52)]
                sin_term = np.sin(2.0 * np.pi * t / 52.0)
                cos_term = np.cos(2.0 * np.pi * t / 52.0)

                A = np.column_stack([np.ones(n), t, sin_term, cos_term])
                coeffs, residuals, rank, sv = np.linalg.lstsq(A, y, rcond=None)

                # Verify full rank for a well-determined solution
                if rank < 4:
                    raise ValueError(f"Design matrix rank deficient: {rank}")

                target_sin = np.sin(2.0 * np.pi * target_t / 52.0)
                target_cos = np.cos(2.0 * np.pi * target_t / 52.0)

                prediction = float(
                    coeffs[0]
                    + coeffs[1] * target_t
                    + coeffs[2] * target_sin
                    + coeffs[3] * target_cos
                )

                if not np.isfinite(prediction):
                    prediction = None
            except Exception:
                prediction = None

        # Fallback: multi-year seasonal average
        if prediction is None:
            collected_values = []
            first_date = dates[0]

            for k in range(1, 10):
                anchor_date = target_end_date - pd.Timedelta(days=364 * k)

                # Stop if even the latest possible matching date is before
                # the first observation
                if anchor_date + pd.Timedelta(days=14) < first_date:
                    break

                date_diffs = np.abs((dates - anchor_date).days).values
                mask = date_diffs <= 14
                if mask.any():
                    collected_values.extend(y[mask].tolist())

            if collected_values:
                prediction = float(np.mean(collected_values))
            else:
                prediction = float(np.mean(y))

    # Clip to nonnegative
    prediction = max(0.0, prediction)

    # Safety: ensure finite
    if not np.isfinite(prediction):
        prediction = float(np.mean(y))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```