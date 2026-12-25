

```python
"""
Additive blend of damped linear trend and seasonal analogue for weekly US influenza hospital admissions.

Mechanism:
- When the last observation is within 28 days of target_end_date (short-lag branch):
  (a) Damped linear trend: take last 3 observations, compute slope = (val_last - val_first) / weeks_span,
      trend_forecast = val_last + 0.5 * slope * horizon_weeks where horizon_weeks = (target_end_date - last_date).days / 7.
  (b) Seasonal analogue: find the observation in history closest to the prior year's Saturday of the target
      ISO week (within 21 days tolerance).
  (c) If both available: forecast = 0.5 * trend_forecast + 0.5 * v_seasonal.
      If only one available, use that one. If neither, use last observation.
- When gap > 28 (long-lag branch): recency-weighted multi-year seasonal average (up to 3 prior years,
  weight 0.7^i, 21-day tolerance).
- Clamp to [0, inf).

Deviation from plan: None. Implementation follows the direction exactly.
"""

import json
import os
import numpy as np
import pandas as pd


def get_saturday_of_iso_week(iso_year, iso_week):
    """Compute the Saturday of a given ISO week in a given ISO year."""
    jan4 = pd.Timestamp(year=iso_year, month=1, day=4)
    monday_week1 = jan4 - pd.Timedelta(days=jan4.dayofweek)
    saturday = monday_week1 + pd.Timedelta(weeks=iso_week - 1, days=5)
    return saturday


def seasonal_analogue(df, target_end_date):
    """Find the observation closest to the prior year's Saturday of the target ISO week (within 21 days)."""
    target_iso = target_end_date.isocalendar()
    tw = int(target_iso[1])
    ty = int(target_iso[0])

    prior_year = ty - 1
    saturday_prior = get_saturday_of_iso_week(prior_year, tw)

    date_diffs = (df["date"] - saturday_prior).abs()
    min_diff = date_diffs.min()

    if min_diff <= pd.Timedelta(days=21):
        closest_idx = date_diffs.idxmin()
        return float(df.loc[closest_idx, "admissions"])

    return None


def damped_linear_trend(df, target_end_date):
    """Damped linear trend from last 3 observations. Returns None on failure."""
    if len(df) < 3:
        return None

    last3 = df.tail(3)
    first_date = last3["date"].iloc[0]
    first_val = float(last3["admissions"].iloc[0])
    last_date = df["date"].iloc[-1]
    last_val = float(df["admissions"].iloc[-1])

    weeks_span = (last_date - first_date).days / 7.0
    horizon_weeks = (target_end_date - last_date).days / 7.0

    if weeks_span > 0 and np.isfinite(weeks_span) and np.isfinite(horizon_weeks):
        slope = (last_val - first_val) / weeks_span
        if np.isfinite(slope):
            forecast = last_val + 0.5 * slope * horizon_weeks
            if np.isfinite(forecast) and forecast >= 0:
                return float(forecast)

    return None


def seasonal_fallback(df, target_end_date):
    """Recency-weighted multi-year seasonal average (up to 3 prior years)."""
    target_iso = target_end_date.isocalendar()
    tw = int(target_iso[1])
    ty = int(target_iso[0])

    years_found = []

    for Y in range(ty - 1, ty - 4, -1):
        saturday_target_week = get_saturday_of_iso_week(Y, tw)
        date_diffs = (df["date"] - saturday_target_week).abs()
        min_diff = date_diffs.min()

        if min_diff <= pd.Timedelta(days=21):
            closest_idx = date_diffs.idxmin()
            value_Y = float(df.loc[closest_idx, "admissions"])
            years_found.append((Y, value_Y))

    if not years_found:
        return float(df["admissions"].iloc[-1])

    values = np.array([v for _, v in years_found], dtype=np.float64)
    weights = np.array([0.7 ** i for i in range(len(years_found))], dtype=np.float64)

    return float(np.sum(weights * values) / np.sum(weights))


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = pd.Timestamp(task.get("issue_date", task["target_end_date"]))

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Keep only observations published by issue_date and before target_end_date
    df = df[(df["date"] <= issue_date) & (df["date"] < target_end_date)].reset_index(drop=True)

    if df.empty:
        forecast = 0.0
    else:
        last_date = df["date"].iloc[-1]
        gap_days = (target_end_date - last_date).days

        if gap_days <= 28:
            # Short-lag branch: blend damped linear trend and seasonal analogue
            trend = damped_linear_trend(df, target_end_date)
            seasonal = seasonal_analogue(df, target_end_date)

            if trend is not None and seasonal is not None:
                forecast = 0.5 * trend + 0.5 * seasonal
            elif trend is not None:
                forecast = trend
            elif seasonal is not None:
                forecast = seasonal
            else:
                forecast = float(df["admissions"].iloc[-1])
        else:
            # Long-lag branch: recency-weighted multi-year seasonal average
            forecast = seasonal_fallback(df, target_end_date)

    # Final safety: ensure finite and nonnegative
    if not np.isfinite(forecast):
        forecast = 0.0
    forecast = max(0.0, float(forecast))

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```