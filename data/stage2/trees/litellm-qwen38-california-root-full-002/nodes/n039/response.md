

```python
#!/usr/bin/env python3
"""
Increased Seasonal Ratio Weight in Short-Lag Blend for Weekly California
Influenza Hospital Admissions Forecasting.

Mechanism: When the gap between the last observation and target_end_date is
<= 28 days and at least 3 observations are available, compute two estimates
and blend them with weights 0.3 (damped trend) and 0.7 (seasonal ratio):

(a) Damped linear trend: OLS on last min(6, n) observations with damping
    factor phi=0.7, extrapolated h = gap_days/7 weekly steps.

(b) Seasonal ratio: target_analogue_date = target_end_date - 364 days;
    last_obs_analogue_date = last_date - 364 days. Find the observation
    closest to each analogue date within 14 days. If both are found and
    last_obs_analogue > 0, then seasonal_forecast = last_obs *
    (target_analogue / last_obs_analogue). Otherwise fall back to
    damped_trend alone.

The blend is: forecast = 0.3 * damped_trend + 0.7 * seasonal_forecast.

Rationale: During the rising phase of flu season, the damped linear trend
underestimates acceleration because it fits a straight line to a convex
curve. The seasonal ratio from the previous year captures the true
non-linear shape of the seasonal peak build-up. Increasing the seasonal
ratio weight from 0.5 to 0.7 reduces systematic under-prediction on the
short-lag origins where the previous year's trajectory is more informative
than a linear extrapolation.

Fallback: When gap > 28 days or fewer than 3 observations, use an annual
analogue (observation closest to target_end_date - 364 days, within 14 days).
If no row is within 14 days, fall back to the mean of the last 4 observations.

The forecast is clipped to be nonnegative and finite.

Deviation from parent: Only the blend weight in the short-lag branch is
changed from 0.5/0.5 to 0.3/0.7. All other logic is identical.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_obs(df, target_date, max_days=14):
    """Find the observation closest to target_date within max_days.
    Returns the admissions value or None if not found."""
    diffs = (df["date"] - target_date).abs()
    idx = diffs.idxmin()
    min_diff = diffs.loc[idx]
    if min_diff <= pd.Timedelta(days=max_days):
        return float(df["admissions"].iloc[idx])
    return None


def main():
    # Read inputs
    history_path = "./input/history.csv"
    task_path = "./input/task.json"
    output_path = "./working/prediction.json"

    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Ensure working directory exists
    os.makedirs("./working", exist_ok=True)

    last_date = df["date"].iloc[-1]
    gap_days = (target_end_date - last_date).days

    n = len(df)

    if gap_days <= 28 and n >= 3:
        # Main mechanism: blend damped trend with seasonal ratio

        # (a) Damped linear trend
        k = min(6, n)
        recent = df.iloc[-k:]
        y = recent["admissions"].values.astype(float)
        x = np.arange(k, dtype=float)

        x_mean = x.mean()
        y_mean = y.mean()
        Sxx = np.sum((x - x_mean) ** 2)
        Sxy = np.sum((x - x_mean) * (y - y_mean))

        if Sxx == 0:
            b = 0.0
        else:
            b = Sxy / Sxx

        y_last = y[-1]
        h = gap_days / 7.0
        phi = 0.7

        if phi == 1.0:
            damped_trend = y_last + b * h
        else:
            damped_sum = phi * (1.0 - phi**h) / (1.0 - phi)
            damped_trend = y_last + b * damped_sum

        # (b) Seasonal ratio
        target_analogue_date = target_end_date - pd.Timedelta(days=364)
        last_obs_analogue_date = last_date - pd.Timedelta(days=364)

        target_analogue = find_closest_obs(df, target_analogue_date, max_days=14)
        last_obs_analogue = find_closest_obs(df, last_obs_analogue_date, max_days=14)

        if (
            target_analogue is not None
            and last_obs_analogue is not None
            and last_obs_analogue > 0
        ):
            seasonal_forecast = y_last * (target_analogue / last_obs_analogue)
        else:
            seasonal_forecast = damped_trend

        # (c) Blend with increased seasonal ratio weight
        forecast = 0.3 * damped_trend + 0.7 * seasonal_forecast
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

    # Write output
    prediction = {"prediction": float(forecast)}
    with open(output_path, "w") as f:
        json.dump(prediction, f)


if __name__ == "__main__":
    main()
```