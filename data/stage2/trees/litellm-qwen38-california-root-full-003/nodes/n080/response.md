

```python
"""
Short-lag latest-observation persistence for weekly California influenza hospital admissions.

Mechanism:
- Compute target_lag_days = (target_end_date - last_observed_date).days
- If target_lag_days <= 28: forecast = the last observed admission value (persistence).
  Rationale: admissions are highly autocorrelated at short horizons, and the recent
  level can change rapidly (e.g., during a flu surge). The single most recent
  observation is a stronger short-horizon signal than a 4-week mean, which dilutes
  the latest information.
- If target_lag_days > 28: fit a parametric harmonic regression (annual + semi-annual
  sinusoids, no linear trend) on all available history using least squares.
  Design matrix: [1, sin(2*pi*t/52), cos(2*pi*t/52), sin(4*pi*t/52), cos(4*pi*t/52)]
  where t = 0, 1, 2, ..., n-1 for sorted observations.
  Forecast at t_target = (target_end_date - dates[0]).days / 7.
- Fallback: if n < 10, lstsq fails, or prediction is non-finite, use the seasonal-naive
  logic (closest observation to target_end_date - 364 days; if gap > 14, use mean of
  rows in the target month of target_year - 1; if no rows in that month, use overall mean).
- Forecast is clipped to nonnegative.

Applicability: Designed for the observed validation regime where ~28 origins have
~14-day lag (short-lag branch) and ~7 origins have 161-203 day lag (harmonic branch).
The short-lag branch is expected to reduce error by using the most recent signal
directly rather than averaging it with older values.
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

    if n == 0:
        prediction = 0.0
    else:
        last_observed_date = dates[-1]
        target_lag_days = (target_end_date - last_observed_date).days

        if target_lag_days <= 28:
            # Short lag: use the last observation (persistence)
            prediction = float(y[-1])
        else:
            # Long lag: parametric harmonic regression
            prediction = None
            if n >= 10:
                try:
                    t = np.arange(n, dtype=float)
                    omega1 = 2.0 * np.pi / 52.0
                    omega2 = 4.0 * np.pi / 52.0
                    X = np.column_stack(
                        [
                            np.ones(n),
                            np.sin(omega1 * t),
                            np.cos(omega1 * t),
                            np.sin(omega2 * t),
                            np.cos(omega2 * t),
                        ]
                    )
                    coeffs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
                    b0, b1, b2, b3, b4 = coeffs

                    t_target = (target_end_date - dates[0]).days / 7.0
                    prediction = (
                        b0
                        + b1 * np.sin(omega1 * t_target)
                        + b2 * np.cos(omega1 * t_target)
                        + b3 * np.sin(omega2 * t_target)
                        + b4 * np.cos(omega2 * t_target)
                    )

                    if not np.isfinite(prediction):
                        prediction = None
                except np.linalg.LinAlgError:
                    prediction = None

            # Fallback: seasonal-naive logic
            if prediction is None:
                target_minus_52w = target_end_date - pd.Timedelta(days=364)
                date_diffs = np.abs((dates - target_minus_52w).days).values
                idx = int(np.argmin(date_diffs))

                if date_diffs[idx] <= 14:
                    prediction = float(y[idx])
                else:
                    target_month = target_end_date.month
                    target_year = target_end_date.year
                    mask = (df["date"].dt.month == target_month) & (
                        df["date"].dt.year == target_year - 1
                    )
                    if mask.any():
                        prediction = float(y[mask.values].mean())
                    else:
                        prediction = float(np.mean(y))

    # Clip to nonnegative
    prediction = max(0.0, float(prediction))

    # Safety: ensure finite
    if not np.isfinite(prediction):
        prediction = float(np.mean(y)) if n > 0 else 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```