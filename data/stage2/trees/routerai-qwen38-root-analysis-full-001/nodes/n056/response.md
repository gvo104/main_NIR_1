```python
#!/usr/bin/env python3
"""
Plain annual analogue for long-lag origins, with damped Holt exponential
smoothing for short-lag origins.

Mechanism:
- For short-lag origins (target_lag_days <= 14 and n_rows >= 6): Apply damped
  Holt's method to the last min(10, n_rows) observations with alpha=0.5,
  beta=0.3, phi=0.85. The forecast horizon H = max(1, round(target_lag_days/7)).
- For short-lag origins (target_lag_days <= 14 and n_rows < 6): use last
  observed value.
- For long-lag origins (target_lag_days > 14):
  1. Compute target_minus_52 = target_end_date - 364 days.
  2. Find the observation in history whose date is closest to target_minus_52.
  3. If the absolute date difference is <= 28 days, prediction = that
     observation's admissions value (plain annual analogue).
  4. Otherwise (no observation within 28 days), prediction = median of all
     admissions in history.
  5. Fallback: if median is not finite or n_rows == 0, use 0.0.
- If n_rows < 4: prediction = last observed value.
- Final guard: clip prediction to [0, inf); replace non-finite values with
  last observed admissions.

Deviation from parent: The seasonal-ratio adjustment on the long-lag branch
has been removed. The parent computed a ratio from 4 current observations
matched to 4 last-year observations and multiplied the annual analogue by
that ratio. The ratio was noisy and amplified estimation error, making the
parent 772 MAE points worse than the plain analogue baseline (n012). This
version reverts to the plain annual analogue for all long-lag origins.
"""

import json
import os

import numpy as np
import pandas as pd


def damped_holt_forecast(y, alpha, beta, phi, H):
    """
    Damped Holt exponential smoothing.

    Parameters:
        y: array of observed values (length n >= 2)
        alpha: level smoothing parameter
        beta: trend smoothing parameter
        phi: damping parameter
        H: forecast horizon in steps

    Returns:
        Point forecast for H steps ahead.
    """
    n = len(y)
    S = np.zeros(n)
    T = np.zeros(n)

    S[0] = y[0]
    T[0] = y[1] - y[0]

    for t in range(1, n):
        S[t] = alpha * y[t] + (1 - alpha) * (S[t - 1] + T[t - 1])
        T[t] = beta * (S[t] - S[t - 1]) + (1 - beta) * phi * T[t - 1]

    # Forecast: S[n-1] + sum_{h=1}^{H} phi^h * T[n-1]
    forecast = S[n - 1]
    for h in range(1, H + 1):
        forecast += (phi ** h) * T[n - 1]

    return forecast


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)
    last_date = df["date"].iloc[-1]
    target_lag_days = (target_end_date - last_date).days

    if n_rows < 4:
        # Fallback: too few rows for any meaningful forecast
        prediction = float(df["admissions"].iloc[-1])
    elif target_lag_days <= 14 and n_rows >= 6:
        # Short-lag: damped Holt exponential smoothing
        n_window = min(10, n_rows)
        y = df["admissions"].tail(n_window).values.astype(float)
        H = max(1, round(target_lag_days / 7))
        prediction = damped_holt_forecast(y, 0.5, 0.3, 0.85, H)
        prediction = max(0.0, float(prediction))
    elif target_lag_days <= 14:
        # Short-lag but insufficient rows (4 or 5): use last observed value
        prediction = float(df["admissions"].iloc[-1])
    else:
        # Long-lag branch: plain annual analogue
        target_minus_52 = target_end_date - pd.Timedelta(days=364)
        date_diffs = (df["date"] - target_minus_52).abs()
        idx = date_diffs.idxmin()
        min_diff_days = date_diffs.loc[idx].days

        if min_diff_days <= 28:
            # Close enough to use the annual analogue directly
            prediction = float(df.loc[idx, "admissions"])
        else:
            # No observation within 28 days of target minus 364; use median
            prediction = float(df["admissions"].median())
            if not np.isfinite(prediction) or n_rows == 0:
                prediction = 0.0

    # Final guard: ensure finite and nonnegative
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = float(df["admissions"].iloc[-1])

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```