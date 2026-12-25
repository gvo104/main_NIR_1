

```python
#!/usr/bin/env python3
"""
Windowed Annual Analogue for Long Gaps - weekly California influenza
hospital admissions forecasting.

Mechanism:
- When gap_days <= 28 and n >= 3: apply damped OLS trend on the last
  min(6, n) weeks with phi=0.7. This captures short-term trend for
  origins where recent data is available.
- When gap_days > 28: compute anchor = target_end_date - 364 days.
  Select all observations within ±14 days of the anchor. If at least one
  is found, forecast = mean of their admissions. If none, expand to
  ±21 days. If still none, fall back to mean of last min(4, n)
  observations.

The windowed annual analogue (±14 days, typically 2-3 weekly points)
reduces week-to-week noise in the seasonal level estimate compared to
using a single nearest point, which is the parent's approach. This
improves accuracy on the 7 long-lag origins where the annual analogue
is the sole forecast mechanism.

All dates are aligned to target_end_date from task.json. No future
observations are used.
"""

import json
import os
import numpy as np
import pandas as pd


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
        # Short-gap branch: damped OLS on last min(6, n) weeks
        h = gap_days / 7.0
        forecast = ols_damped_trend(y, h, phi_ols=0.7)
    else:
        # Long-gap branch: windowed annual analogue
        anchor = target_end_date - pd.Timedelta(days=364)

        # Try ±14 days first
        mask = (df["date"] - anchor).abs() <= pd.Timedelta(days=14)
        selected = df[mask]

        if len(selected) >= 1:
            forecast = float(selected["admissions"].mean())
        else:
            # Expand to ±21 days
            mask = (df["date"] - anchor).abs() <= pd.Timedelta(days=21)
            selected = df[mask]

            if len(selected) >= 1:
                forecast = float(selected["admissions"].mean())
            else:
                # Final fallback: mean of last min(4, n) observations
                k = min(4, n)
                forecast = float(y[-k:].mean())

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