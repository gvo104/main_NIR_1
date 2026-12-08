```python
#!/usr/bin/env python3
"""
Seasonal-ratio adjusted annual analogue for long-lag origins, with damped Holt
exponential smoothing for short-lag origins.

Mechanism:
- For short-lag origins (target_lag_days <= 14 and n_rows >= 6): Apply damped
  Holt's method to the last min(10, n_rows) observations with alpha=0.5,
  beta=0.3, phi=0.85. The forecast horizon H = max(1, round(target_lag_days/7)).
- For long-lag origins (target_lag_days > 14 and n_rows >= 55):
  1. Find annual analogue A: the observation closest to target_end_date - 364 days.
  2. Take the last 4 observations. For each, find the closest observation in
     history to (that date - 364 days). Require within 21 days.
  3. Compute ratio = current_avg / LY_avg, clipped to [0.3, 3.0].
  4. prediction = ratio * A, clipped to [0, infinity).
  Fallbacks: if LY_avg < 50 or fewer than 4 of the last 4 observations have a
  matching last-year observation within 21 days, use plain annual analogue A.
- For long-lag with n_rows < 55: use median of all admissions.
- Fallbacks: if n_rows < 4, use last observed value.

Deviation from plan: None material. The implementation follows the plan exactly.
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
        # Long-lag branch
        if n_rows < 55:
            prediction = float(df["admissions"].median())
        else:
            # Step 1: Annual analogue A
            target_minus_52 = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - target_minus_52).abs()
            idx = date_diffs.idxmin()
            A = float(df.loc[idx, "admissions"])

            # Step 2: Last 4 observations and their last-year counterparts
            last4 = df.tail(4)
            current_vals = last4["admissions"].values.astype(float)
            current_avg = float(np.mean(current_vals))

            ly_vals = []
            matches = 0
            for _, row in last4.iterrows():
                ly_date = row["date"] - pd.Timedelta(days=364)
                diffs = (df["date"] - ly_date).abs()
                min_diff = diffs.min()
                if min_diff <= pd.Timedelta(days=21):
                    ly_idx = diffs.idxmin()
                    ly_vals.append(float(df.loc[ly_idx, "admissions"]))
                    matches += 1

            # Fallback: if fewer than 4 of last 4 have matching last-year obs
            if matches < 4:
                prediction = A
            else:
                LY_avg = float(np.mean(ly_vals))
                if LY_avg < 50:
                    # Fallback: denominator too small, use plain analogue
                    prediction = A
                else:
                    ratio = current_avg / LY_avg
                    ratio = float(np.clip(ratio, 0.3, 3.0))
                    prediction = ratio * A
                    prediction = max(0.0, float(prediction))

    # Ensure finite and nonnegative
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