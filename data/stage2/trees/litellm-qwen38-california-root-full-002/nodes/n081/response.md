

```python
#!/usr/bin/env python3
"""
Exponential Trend for Rising-Phase Acceleration in Weekly California
Influenza Hospital Admissions Forecasting.

Mechanism: When the gap between the last observation and target_end_date is
<= 28 days and at least 3 observations are available, compute two estimates
and blend them with weights 0.3 (exponential/damped trend) and 0.7 (seasonal ratio):

(a) Exponential (log-linear) trend: Take the last k=min(6,n) weeks.
    Compute log_y = ln(max(y,1)) to avoid log(0). Fit log_y = a + b*x via
    OLS (x=0..k-1). If b > 0 (rising phase), extrapolate:
    trend_est = exp(a + b*(k-1 + h)) where h = gap_days/7.
    If b <= 0, fall back to the damped linear trend (OLS slope on original
    scale, damping factor phi=0.7).

(b) Seasonal ratio: target_analogue_date = target_end_date - 364 days;
    last_obs_analogue_date = last_date - 364 days. Find the observation
    closest to each analogue date within 14 days. If both are found and
    last_obs_analogue > 0, then seasonal_forecast = last_obs *
    (target_analogue / last_obs_analogue). Otherwise fall back to
    the trend estimate alone.

The blend is: forecast = 0.3 * trend_est + 0.7 * seasonal_forecast.

Rationale: During the rising phase of flu season, admissions grow
approximately exponentially. A log-linear fit captures this convex
acceleration better than a damped linear trend, reducing systematic
under-prediction on short-lag origins where the season is building
toward peak.

Fallback: When gap > 28 days or fewer than 3 observations, use an annual
analogue (observation closest to target_end_date - 364 days, within 14 days).
If no row is within 14 days, fall back to the mean of the last 4 observations.

The forecast is clipped to be nonnegative and finite.

Deviation from parent: The damped linear trend in the short-lag branch is
replaced by a log-linear (exponential) trend when the log-space slope is
positive. The damped linear trend is retained as a fallback when the
log-space slope is non-positive.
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


def damped_linear_trend(y, gap_days, phi=0.7):
    """Compute damped linear trend extrapolation on the given values."""
    k = len(y)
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

    if phi == 1.0:
        return y_last + b * h
    else:
        damped_sum = phi * (1.0 - phi ** h) / (1.0 - phi)
        return y_last + b * damped_sum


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
        # Main mechanism: blend exponential/damped trend with seasonal ratio

        # (a) Exponential (log-linear) trend with damped linear fallback
        k = min(6, n)
        recent = df.iloc[-k:]
        y = recent["admissions"].values.astype(float)
        x = np.arange(k, dtype=float)

        # Compute log-y (avoid log(0))
        log_y = np.log(np.maximum(y, 1.0))

        # OLS on log scale
        x_mean = x.mean()
        log_y_mean = log_y.mean()
        Sxx = np.sum((x - x_mean) ** 2)
        Sxy_log = np.sum((x - x_mean) * (log_y - log_y_mean))

        if Sxx == 0:
            b_log = 0.0
        else:
            b_log = Sxy_log / Sxx

        a_log = log_y_mean - b_log * x_mean
        h = gap_days / 7.0

        if b_log > 0:
            # Rising phase: use exponential extrapolation
            trend_est = np.exp(a_log + b_log * (k - 1 + h))
        else:
            # Non-rising: fall back to damped linear trend
            trend_est = damped_linear_trend(y, gap_days, phi=0.7)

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
            seasonal_forecast = y[-1] * (target_analogue / last_obs_analogue)
        else:
            seasonal_forecast = trend_est

        # (c) Blend
        forecast = 0.3 * trend_est + 0.7 * seasonal_forecast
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