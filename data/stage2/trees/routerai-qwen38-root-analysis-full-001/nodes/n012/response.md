```python
#!/usr/bin/env python3
"""
Damped Holt exponential smoothing for short-lag origins, with annual analogue
fallback for long-lag origins.

Mechanism:
- For short-lag origins (target_lag_days <= 14 and n_rows >= 6): Apply damped
  Holt's method to the last min(10, n_rows) observations with alpha=0.5,
  beta=0.3, phi=0.85. The forecast horizon H = round(target_lag_days / 7)
  weeks. The damped trend prevents overshoot during deceleration and
  undershoot during acceleration compared to a simple linear fit.
- For long-lag origins (target_lag_days > 14): Use the annual analogue
  (closest observation to target_end_date - 364 days). If fewer than 55 rows,
  fall back to the median.
- Fallbacks: If n_rows < 4, use last observed value. If n_rows in [4,5] with
  short lag, use last observed value.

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
        
        alpha = 0.5
        beta = 0.3
        phi = 0.85
        
        prediction = damped_holt_forecast(y, alpha, beta, phi, H)
        prediction = max(0.0, float(prediction))
    elif target_lag_days <= 14:
        # Short-lag but insufficient rows (4 or 5): use last observed value
        prediction = float(df["admissions"].iloc[-1])
    else:
        # Long-lag: annual analogue at 364-day (52-week) offset
        if n_rows < 55:
            prediction = float(df["admissions"].median())
        else:
            target_minus_52 = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - target_minus_52).abs()
            idx = date_diffs.idxmin()
            prediction = float(df.loc[idx, "admissions"])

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