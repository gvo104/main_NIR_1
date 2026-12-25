

```python
"""
Persistence for short-lag origins and trend-free harmonic annual model for
long-lag origins, for weekly California influenza hospital admissions.

Mechanism:
- Compute target_lag_days = (target_end_date - last_observed_date).days
- If target_lag_days <= 28 (short lag):
  - prediction = last observed admissions (persistence)
  - If no history, prediction = 0
- If target_lag_days > 28 (long lag):
  - Let d = (date - first_observed_date).days for all history rows
  - Let target_d = (target_end_date - first_observed_date).days
  - Fit admissions ~ intercept + sin(2*pi*d/364) + cos(2*pi*d/364)
    using np.linalg.lstsq
  - prediction = intercept + a*sin(2*pi*target_d/364) + b*cos(2*pi*target_d/364)
  - If n < 8, fit is unavailable or nonfinite, or prediction < 0:
    fall back to multi-year seasonal average: mean of rows within 14 days
    of target_end_date - 364*k for k=1..9, else overall mean
- Clip to nonnegative, ensure finite.

Rationale: The harmonic model uses only calendar phase (seasonal position),
so it can forecast stale targets without unbounded trend extrapolation.
For the long-lag case where the last observation is months old, the annual
seasonal shape provides a much better anchor than the stale value. The
short-lag branch uses simple persistence to avoid slope overfitting on
few recent points.
"""

import json
import os
import numpy as np
import pandas as pd


def _seasonal_fallback(dates, y, target_end_date):
    """Multi-year seasonal average: mean of rows within 14 days of
    target_end_date - 364*k for k=1..9, else overall mean."""
    first_date = dates[0]
    collected_values = []

    for k in range(1, 10):
        anchor_date = target_end_date - pd.Timedelta(days=364 * k)
        if anchor_date + pd.Timedelta(days=14) < first_date:
            break
        date_diffs = np.abs((dates - anchor_date).days).values
        mask = date_diffs <= 14
        if mask.any():
            collected_values.extend(y[mask].tolist())

    if collected_values:
        return float(np.mean(collected_values))
    else:
        return float(np.mean(y))


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        dates = pd.DatetimeIndex(df["date"].values)
        y = df["admissions"].values.astype(float)

        last_observed_date = dates[-1]
        target_lag_days = (target_end_date - last_observed_date).days

        if target_lag_days <= 28:
            # Short lag: persistence
            prediction = float(y[-1])
        else:
            # Long lag: trend-free harmonic annual model
            first_date = dates[0]
            d = (dates - first_date).days.values.astype(float)
            target_d = float((target_end_date - first_date).days)

            if n < 8:
                # Not enough data for reliable harmonic fit, use fallback
                prediction = _seasonal_fallback(dates, y, target_end_date)
            else:
                # Build design matrix: [1, sin(2*pi*d/364), cos(2*pi*d/364)]
                phase = 2.0 * np.pi * d / 364.0
                X = np.column_stack([np.ones(n), np.sin(phase), np.cos(phase)])

                # Fit using least squares
                coeffs, residuals, rank, sv = np.linalg.lstsq(X, y, rcond=None)

                # Predict at target phase
                target_phase = 2.0 * np.pi * target_d / 364.0
                X_target = np.array([1.0, np.sin(target_phase), np.cos(target_phase)])
                prediction = float(X_target @ coeffs)

                if not np.isfinite(prediction) or prediction < 0:
                    prediction = _seasonal_fallback(dates, y, target_end_date)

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