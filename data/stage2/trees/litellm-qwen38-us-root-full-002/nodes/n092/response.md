

```python
#!/usr/bin/env python3
"""
Trend-extrapolated short-lag seasonal blend for weekly US influenza hospital admissions.

Mechanism:
- Read history.csv and task.json; sort by date.
- Compute w = (target_end_date - last_obs_date).days / 7.0.
- If n == 0: prediction = 0. If n == 1: prediction = last value.
- If n >= 2 and w <= 4 (short-lag branch):
    (1) Fit OLS linear trend on the last min(6, n) observations using
        week-index (days from first of window / 7) as x and admissions as y.
    (2) Extrapolate the fitted line to x_target = (target_end_date - first_of_window).days / 7.
    (3) trend_val = max(0, extrapolated_value). Fallback: if extrapolated value is
        negative or the fit fails (zero variance in x), use last_obs_value.
    (4) Compute seasonal_avg via multi-year same-ISO-week matching (closest Saturday
        within 7 days, mean of matches). Fallback: if no seasonal matches, seasonal_avg = trend_val.
    (5) prediction = 0.7 * trend_val + 0.3 * seasonal_avg. Clip to >= 0.
- If n >= 2 and w > 4 (long-lag branch):
    Retain parent's multi-year same-week average unchanged.
    Determine target ISO week from target_end_date.
    For each distinct calendar year in history, compute the Saturday of that ISO week.
    Find the closest history date to that Saturday; include it only if within 7 days.
    prediction = mean of collected values.
    Fallback: if no values collected, use overall median of admissions.
- Clip to >= 0. Write finite JSON.

Deviation from parent: The short-lag branch replaces the last-observation persistence
with a linear trend extrapolation (OLS on last up to 6 weeks projected to target_end_date).
This captures the rising/falling trajectory during seasonal onset/decline, which a single
point cannot, while the 0.7/0.3 blend with the seasonal anchor provides magnitude calibration.
"""

import json
import os
import math
from datetime import datetime, timedelta
import numpy as np
import pandas as pd


def saturday_of_iso_week(year, week):
    """Return the Saturday (as datetime) of the given ISO week in the given calendar year."""
    jan4 = datetime(year, 1, 4)
    monday_w1 = jan4 - timedelta(days=jan4.weekday())
    monday_target = monday_w1 + timedelta(weeks=week - 1)
    saturday = monday_target + timedelta(days=5)
    return saturday


def compute_seasonal_avg(df, target_end_date):
    """Compute multi-year average of the target ISO week across available prior years.

    Returns the mean of matched values, or None if no values are found.
    """
    target_iso = target_end_date.isocalendar()
    target_week = target_iso[1]  # ISO week number

    years = sorted(df["date"].dt.year.unique())

    values = []
    for year in years:
        candidate = saturday_of_iso_week(int(year), target_week)
        candidate_ts = pd.Timestamp(candidate)

        diffs = (df["date"] - candidate_ts).abs()
        min_diff = diffs.min()

        if min_diff <= pd.Timedelta(days=7):
            idx = diffs.idxmin()
            values.append(float(df["admissions"].iloc[idx]))

    if len(values) >= 1:
        return float(np.mean(values))
    return None


def fit_trend_extrapolate(df, target_end_date):
    """Fit OLS on last min(6, n) observations and extrapolate to target_end_date.

    Returns trend_val. If fit fails (zero variance in x) or extrapolated value is
    negative, returns last_obs_value as fallback.
    """
    n = len(df)
    window_size = min(6, n)
    window = df.iloc[-window_size:].reset_index(drop=True)

    first_of_window = window["date"].iloc[0]
    last_obs_value = float(window["admissions"].iloc[-1])

    # x = week index relative to first of window (using actual day differences)
    x = ((window["date"] - first_of_window).dt.days / 7.0).values.astype(float)
    y = window["admissions"].values.astype(float)

    # Check for zero variance in x (all dates the same or too close)
    ss_xx = np.sum((x - x.mean()) ** 2)
    if ss_xx < 1e-10:
        return last_obs_value

    # OLS: y = intercept + slope * x
    x_mean = x.mean()
    y_mean = y.mean()
    ss_xy = np.sum((x - x_mean) * (y - y_mean))
    slope = ss_xy / ss_xx
    intercept = y_mean - slope * x_mean

    # x_target = (target_end_date - first_of_window).days / 7.0
    x_target = (target_end_date - first_of_window).days / 7.0
    extrapolated = intercept + slope * x_target

    if extrapolated < 0:
        return last_obs_value

    return float(extrapolated)


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    elif n == 1:
        prediction = float(df["admissions"].iloc[0])
    else:
        last_obs_date = df["date"].iloc[-1]
        w = (target_end_date - last_obs_date).days / 7.0

        if w <= 4:
            # Short-lag branch: trend-extrapolated seasonal blend
            trend_val = fit_trend_extrapolate(df, target_end_date)
            seasonal_avg = compute_seasonal_avg(df, target_end_date)

            if seasonal_avg is not None:
                prediction = 0.7 * trend_val + 0.3 * seasonal_avg
            else:
                # Fallback: no seasonal values found, use trend_val
                prediction = trend_val
            prediction = max(0.0, prediction)

        else:
            # Long-lag branch: multi-year same-week average (unchanged from parent)
            seasonal_avg = compute_seasonal_avg(df, target_end_date)

            if seasonal_avg is not None:
                prediction = seasonal_avg
            else:
                prediction = float(df["admissions"].median())
            prediction = max(0.0, prediction)

    # Ensure finite
    if not math.isfinite(prediction):
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```