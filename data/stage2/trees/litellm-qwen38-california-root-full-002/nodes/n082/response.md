

```python
#!/usr/bin/env python3
"""
Seasonal-ratio short-lag forecast for weekly California influenza
hospital admissions.

Mechanism: When the gap between the last observation and target_end_date is
<= 28 days, use prior-year seasonal anchors to forecast. Specifically:
  1. Find A_target: admissions at the nearest date to (target_end_date - 364 days) within 14 days.
  2. Find A_last: admissions at the nearest date to (last_date - 364 days) within 14 days.
  3. If both exist and A_last > 0: forecast = A_target * clip(last_admissions / A_last, 0.5, 2.0)
  4. If A_target exists but A_last is missing or <= 0: forecast = A_target
  5. If A_target is missing: fall back to damped OLS trend on last 6 weeks (phi=0.7, h=gap_days/7)

When gap_days > 28: keep the parent fallback (nearest target-364 within 14 days, else mean of last 4).

This approach exploits the seasonal shape from the prior year while scaling by
current season intensity via the ratio of current last observation to the
prior-year same-period observation. This is expected to outperform the parent
damped OLS trend when the local 6-week slope misses seasonal acceleration,
especially when both 364-day anchors exist within 14 days.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_admissions(df, target_date, max_days=14):
    """Find admissions at the nearest date to target_date within max_days.
    Returns None if no date is within the tolerance."""
    diffs = (df["date"] - target_date).abs()
    idx = diffs.idxmin()
    min_diff = diffs.loc[idx]
    if min_diff <= pd.Timedelta(days=max_days):
        return float(df["admissions"].iloc[idx])
    return None


def ols_damped_trend(y, h, phi=0.7):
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
    if phi == 1.0:
        return y_last + b * h
    else:
        damped_sum = phi * (1.0 - phi**h) / (1.0 - phi)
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
    last_admissions = float(df["admissions"].iloc[-1])

    if gap_days <= 28:
        # Seasonal-ratio branch
        target_minus_364 = target_end_date - pd.Timedelta(days=364)
        last_minus_364 = last_date - pd.Timedelta(days=364)

        A_target = find_nearest_admissions(df, target_minus_364, max_days=14)
        A_last = find_nearest_admissions(df, last_minus_364, max_days=14)

        if A_target is not None:
            if A_last is not None and A_last > 0:
                ratio = last_admissions / A_last
                ratio = float(np.clip(ratio, 0.5, 2.0))
                forecast = A_target * ratio
            else:
                forecast = A_target
        else:
            # Fallback: damped OLS trend
            if n >= 3:
                h = gap_days / 7.0
                forecast = ols_damped_trend(y, h, phi=0.7)
            else:
                forecast = last_admissions if n >= 1 else 0.0
    else:
        # Fallback for gap_days > 28: annual analogue
        target_minus_364 = target_end_date - pd.Timedelta(days=364)
        A_target = find_nearest_admissions(df, target_minus_364, max_days=14)
        if A_target is not None:
            forecast = A_target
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