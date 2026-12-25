

```python
"""
Holt's damped exponential smoothing for short-lag, annual analogue for long-lag.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 60: implement Holt's damped exponential smoothing over the full history.
  Parameters: alpha=0.3, beta=0.1, phi=0.9.
  Initialize l_1 = y_1, b_1 = y_2 - y_1 (or 0 if only 1 obs).
  Iterate for t=2..T:
      l_t = alpha*y_t + (1-alpha)*(l_{t-1} + phi*b_{t-1})
      b_t = beta*(l_t - l_{t-1}) + (1-beta)*phi*b_{t-1}
  Forecast horizon h = max(1, round(lag_days/7)).
  Forecast = l_T + b_T * sum(phi^j for j=1..h).
- If lag_days > 60: use the parent's annual analogue hierarchy unchanged.
- Fallback: if len(df) < 2, forecast = last observation.
- Ensure forecast >= 0 and finite.

Rationale: Holt's method integrates all history into level and trend components
via exponentially decaying weights, giving a more robust forecast than the
parent's 2-point difference. The damping factor phi=0.9 prevents the trend
from extrapolating indefinitely, making it suitable for volatile transition
phases where a 2-point difference can be noisy.
"""

import json
import os
import numpy as np
import pandas as pd


def holt_damped_forecast(y, alpha, beta, phi, h):
    """Compute Holt's damped exponential smoothing forecast.

    Parameters:
        y: array of observations
        alpha: level smoothing parameter
        beta: trend smoothing parameter
        phi: damping factor
        h: forecast horizon in steps
    Returns:
        Point forecast
    """
    n = len(y)
    if n == 1:
        return float(y[0])

    l = float(y[0])
    b = float(y[1] - y[0])

    for t in range(1, n):
        l_prev = l
        l = alpha * y[t] + (1.0 - alpha) * (l + phi * b)
        b = beta * (l - l_prev) + (1.0 - beta) * phi * b

    # Damped trend multiplier: sum(phi^j for j=1..h)
    phi_sum = sum(phi**j for j in range(1, h + 1))
    forecast = l + b * phi_sum
    return forecast


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.to_datetime(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback for empty history (should not occur per spec)
    if df.empty:
        forecast = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": forecast}, f)
        return

    # Compute lag: how many days between the last observed date and target_end_date
    last_observed_date = df["date"].iloc[-1]
    lag_days = (target_end_date - last_observed_date).days

    if lag_days <= 60:
        # Short-lag: Holt's damped exponential smoothing over full history
        y = df["admissions"].values.astype(float)
        if len(y) < 2:
            forecast = float(y[0])
        else:
            h = max(1, round(lag_days / 7))
            forecast = holt_damped_forecast(y, alpha=0.3, beta=0.1, phi=0.9, h=h)
    else:
        # Long-lag: annual analogue hierarchy (same as parent)
        target_minus_1yr = target_end_date - pd.Timedelta(days=364)
        date_diff = (df["date"] - target_minus_1yr).abs()

        forecast = None

        # Step 1: closest within ±14 days
        mask_14 = date_diff <= pd.Timedelta(days=14)
        if mask_14.any():
            candidates = df[mask_14].copy()
            candidates["diff"] = (candidates["date"] - target_minus_1yr).abs()
            closest = candidates.loc[candidates["diff"].idxmin()]
            forecast = float(closest["admissions"])

        # Step 2: closest within ±28 days
        if forecast is None:
            mask_28 = date_diff <= pd.Timedelta(days=28)
            if mask_28.any():
                candidates = df[mask_28].copy()
                candidates["diff"] = (candidates["date"] - target_minus_1yr).abs()
                closest = candidates.loc[candidates["diff"].idxmin()]
                forecast = float(closest["admissions"])

        # Step 3: median of same calendar month in the previous year
        if forecast is None:
            target_month = target_end_date.month
            prev_year = target_end_date.year - 1
            mask_month_prev = (df["date"].dt.month == target_month) & (
                df["date"].dt.year == prev_year
            )
            if mask_month_prev.any():
                forecast = float(df.loc[mask_month_prev, "admissions"].median())

        # Step 4: median of same calendar month (any year)
        if forecast is None:
            mask_month = df["date"].dt.month == target_end_date.month
            if mask_month.any():
                forecast = float(df.loc[mask_month, "admissions"].median())

        # Step 5: median of all observations
        if forecast is None:
            forecast = float(df["admissions"].median())

    # Ensure nonnegative and finite
    forecast = max(0.0, float(forecast))
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```