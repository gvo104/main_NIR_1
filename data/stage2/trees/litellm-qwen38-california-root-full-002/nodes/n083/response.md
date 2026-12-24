

```python
#!/usr/bin/env python3
"""
Capped-ratio long-lag seasonal fallback for weekly California influenza
hospital admissions.

Mechanism:
- When gap_days <= 28 and n >= 3: use damped OLS trend on last 6 weeks
  (phi=0.7), same as parent.
- When gap_days <= 28 and n < 3: use last observation.
- When gap_days > 28 (long-lag branch):
  - A = admissions at nearest date to (target_end_date - 364) within 14 days
  - D = admissions at nearest date to (last_date - 364) within 14 days
  - If A exists and D > 0:
      index = clip(last_admissions / D, 0.5, 2.0)
      forecast = 0.5 * A + 0.5 * A * index
  - If A exists but D is missing or <= 0: forecast = A
  - If A is missing: mean of last 4 observations (or 0 if none)

Rationale: For origins with large gaps (>28 days), the current released
levels may indicate a different season intensity than the prior year.
The capped ratio (last_admissions / D) captures this relative-level signal
while the cap [0.5, 2.0] limits variance. The 50/50 blend preserves
seasonality from the prior-year anchor while adjusting for current intensity.

Control check (sample n083):
  target_end_date=2024-11-16, last_date=2024-04-27, gap_days=203>28
  A = admissions at 2023-11-18 = 360
  D = admissions at 2023-04-29 (nearest to 2023-04-28) = 26
  last_admissions = 151
  index = clip(151/26, 0.5, 2.0) = 2.0
  forecast = 0.5*360 + 0.5*360*2.0 = 540
"""

import json
import os
import numpy as np
import pandas as pd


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


def find_nearest_admissions(df, target_date, max_days=14):
    """Find admissions at the nearest date to target_date within max_days.
    Returns None if no date is within max_days."""
    diffs = (df["date"] - target_date).abs()
    idx = diffs.idxmin()
    min_diff = diffs.loc[idx]
    if min_diff <= pd.Timedelta(days=max_days):
        return float(df["admissions"].iloc[idx])
    return None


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

    n = len(df)
    if n == 0:
        prediction = {"prediction": 0.0}
        with open(output_path, "w") as f:
            json.dump(prediction, f)
        return

    last_date = df["date"].iloc[-1]
    gap_days = (target_end_date - last_date).days
    y = df["admissions"].values.astype(float)

    if gap_days <= 28 and n >= 3:
        # Main mechanism: damped OLS trend on last 6 weeks
        h = gap_days / 7.0
        forecast = ols_damped_trend(y, h, phi=0.7)
    elif gap_days <= 28 and n < 3:
        # Too few observations for trend, use last observation
        forecast = float(y[-1])
    else:
        # Long-lag branch (gap_days > 28)
        # Find A: nearest date to target_end_date - 364 within 14 days
        target_minus_364 = target_end_date - pd.Timedelta(days=364)
        A = find_nearest_admissions(df, target_minus_364, max_days=14)

        if A is not None:
            # Find D: nearest date to last_date - 364 within 14 days
            last_minus_364 = last_date - pd.Timedelta(days=364)
            D = find_nearest_admissions(df, last_minus_364, max_days=14)

            if D is not None and D > 0:
                last_admissions = float(y[-1])
                index = np.clip(last_admissions / D, 0.5, 2.0)
                forecast = 0.5 * A + 0.5 * A * index
            else:
                # D is missing or <= 0, use A directly
                forecast = A
        else:
            # A is missing, use mean of last 4 observations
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