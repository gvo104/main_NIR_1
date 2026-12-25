

```python
#!/usr/bin/env python3
"""
Windowed Damped Holt Exponential Smoothing for weekly California influenza
hospital admissions.

Mechanism: When the gap between the last observation and target_end_date is
<= 28 days and at least 3 observations are available, apply Holt's damped
exponential smoothing (alpha=0.5, beta=0.3, phi=0.8) to only the last
min(12, n) observations. This windowed approach preserves the adaptive
level-and-trend tracking of Holt's method while eliminating contamination
from off-season (summer/early-fall) low values that would pull the level
estimate down in a full-series approach. The 12-week window captures the
accelerating trend into flu season without the drag of months of low
admissions.

Forecast h = gap_days/7.0 weekly steps ahead:
F = L + phi*T*(1-phi^h)/(1-phi)

If the Holt forecast is non-finite or negative, fall back to OLS damped
trend on last 6 weeks (phi=0.7).

Fallback for long gaps (>28 days) or n<3: annual analogue within 14 days
of target_end_date - 364 days, else mean of last 4 observations.

The forecast is clipped to be nonnegative and finite.
"""

import json
import os
import numpy as np
import pandas as pd


def holt_damped_forecast(y, alpha, beta, phi, h):
    """Apply Holt's damped exponential smoothing and forecast h steps ahead."""
    n = len(y)
    if n == 0:
        return 0.0
    if n == 1:
        L = y[0]
        T = 0.0
    else:
        L = y[0]
        T = y[1] - y[0]
        for t in range(1, n):
            L_prev = L
            L = alpha * y[t] + (1.0 - alpha) * (L + phi * T)
            T = beta * (L - L_prev) + (1.0 - beta) * phi * T

    if phi == 1.0:
        F = L + T * h
    else:
        F = L + phi * T * (1.0 - phi**h) / (1.0 - phi)
    return F


def ols_damped_trend(y, h, phi_ols=0.7):
    """OLS on last min(6, n) observations with damped trend extrapolation."""
    k = min(6, len(y))
    recent = y[-k:]
    x = np.arange(k, dtype=float)
    y_arr = recent.astype(float)
    x_mean = x.mean()
    y_mean = y_arr.mean()
    Sxx = np.sum((x - x_mean) ** 2)
    Sxy = np.sum((x - x_mean) * (y_arr - y_mean))
    if Sxx == 0:
        b = 0.0
    else:
        b = Sxy / Sxx
    y_last = y_arr[-1]
    if phi_ols == 1.0:
        return y_last + b * h
    else:
        damped_sum = phi_ols * (1.0 - phi_ols**h) / (1.0 - phi_ols)
        return y_last + b * damped_sum


def main():
    history_path = "./input/history.csv"
    task_path = "./input/task.json"
    output_path = "./working/prediction.json"

    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    os.makedirs("./working", exist_ok=True)

    last_date = df["date"].iloc[-1]
    gap_days = (target_end_date - last_date).days
    n = len(df)
    y = df["admissions"].values.astype(float)

    if gap_days <= 28 and n >= 3:
        # Main mechanism: Holt's damped exponential smoothing on last 12 weeks
        window = min(12, n)
        y_window = y[-window:]

        alpha = 0.5
        beta = 0.3
        phi = 0.8
        h = gap_days / 7.0

        forecast = holt_damped_forecast(y_window, alpha, beta, phi, h)

        # Fallback if Holt gives non-finite or negative
        if not np.isfinite(forecast) or forecast < 0:
            forecast = ols_damped_trend(y, h, phi_ols=0.7)
    else:
        # Fallback: annual analogue
        target_minus_364 = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - target_minus_364).abs()
        idx = diffs.idxmin()
        min_diff = diffs.loc[idx]

        if min_diff <= pd.Timedelta(days=14):
            forecast = float(df["admissions"].iloc[idx])
        else:
            k = min(4, n)
            forecast = float(df["admissions"].iloc[-k:].mean())

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

    prediction = {"prediction": float(forecast)}
    with open(output_path, "w") as f:
        json.dump(prediction, f)


if __name__ == "__main__":
    main()
```