

```python
"""
Recent Linear Trend Extrapolation for weekly Illinois influenza hospital admissions.

Mechanism:
- Primary (lag <= 30 days, last_obs > 5): OLS linear fit on last min(8, n) weeks,
  extrapolated to target_end_date. Forecast = max(0, a + b * t_target).
- Long lag (> 60 days): attempt linear trend; if slope < 0 or prediction < 0,
  fall back to annual analogue (observation closest to target_end_date - 365 days).
- Intermediate lag (30 < lag <= 60) or deep trough (last_obs <= 5 with lag <= 30):
  use annual analogue.

Note: The planner's check example used 6 rows and contained a date arithmetic error
(t_target reported as 8; correct value is 7 for 2024-10-05 to 2024-11-23).
This implementation follows the stated formula: window = last min(8, n) rows,
t_target = (target_end_date - first_date_in_window).days / 7.0.
"""

import json
import os

import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    last_date = df["date"].iloc[-1]
    last_obs = float(df["admissions"].iloc[-1])

    target_lag_days = (target_end_date - last_date).days

    def annual_analogue():
        """Return the admission value of the observation closest to target_end_date - 365 days."""
        target_analogue_date = target_end_date - pd.Timedelta(days=365)
        date_diffs = (df["date"] - target_analogue_date).abs()
        idx = date_diffs.idxmin()
        return float(df["admissions"].iloc[idx])

    def linear_trend():
        """
        OLS linear fit on last min(8, n) rows.
        Returns (prediction, slope) or a single float if degenerate.
        """
        window_size = min(8, n)
        window = df.iloc[-window_size:].reset_index(drop=True)
        w = len(window)

        if w < 2:
            return float(window["admissions"].iloc[0]), 0.0

        t = np.arange(w, dtype=float)
        y = window["admissions"].values.astype(float)

        t_mean = t.mean()
        y_mean = y.mean()
        S_xx = float(np.sum((t - t_mean) ** 2))

        if S_xx == 0:
            return float(y[0]), 0.0

        S_xy = float(np.sum((t - t_mean) * (y - y_mean)))
        b = S_xy / S_xx
        a = y_mean - b * t_mean

        first_date_in_window = window["date"].iloc[0]
        t_target = (target_end_date - first_date_in_window).days / 7.0

        raw = a + b * t_target
        return max(0.0, raw), b

    # Decision logic
    if target_lag_days <= 30 and last_obs > 5:
        # Primary path: linear trend extrapolation
        prediction, _ = linear_trend()
    elif target_lag_days > 60:
        # Long lag: try linear, fall back to annual analogue if declining or negative
        pred, slope = linear_trend()
        if pred < 0 or slope < 0:
            prediction = annual_analogue()
        else:
            prediction = pred
    elif target_lag_days <= 30:
        # Short lag but deep trough (last_obs <= 5): annual analogue
        prediction = annual_analogue()
    else:
        # Intermediate lag (30 < lag <= 60): try linear with fallback
        pred, slope = linear_trend()
        if pred < 0 or slope < 0:
            prediction = annual_analogue()
        else:
            prediction = pred

    # Ensure finite and nonnegative
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```