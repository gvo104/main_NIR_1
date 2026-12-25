

```python
"""
Single-year analogue for long-lag influenza hospital admission forecasting.

Mechanism:
1. Compute lag_days = (target_end_date - last_observed_date).days
2. If lag_days <= 28 (short-lag branch):
   - Compute analogue_value using the fallback chain (exact match at target-364d, ±7d,
     same-month median of prior year, last-52 median).
   - Find prior-year counterpart of last observation (last_date - 364d, exact or ±7d).
   - Take the last min(6, n) observations and fit OLS linear regression of admissions
     on week-index (0-based from the first of these observations).
   - Extrapolate to the week-index corresponding to target_end_date:
     x_target = (target_end_date - first_trend_date).days / 7.
   - If extrapolated value is negative, clamp to 0.
   - prediction = analogue_value * (trend_projected / prior_year_value).
   - Fallback: if fewer than 3 observations available for trend, use last_obs_value directly.
   - If prior_year_value is not found or is 0, use analogue_value.
3. If lag_days > 28 (long-lag branch):
   - Use ONLY the k=1 analogue: anchor_date = target_end_date - 364 days.
   - Find value at anchor_date via exact match or ±7d tolerance.
   - If found and finite and >= 0: prediction = that value.
   - Else: fall back to the full analogue chain (exact at target-364d, ±7d,
     same-month median of prior year, last-52 median).
   - This avoids diluting the strongest seasonal signal with noisier or unavailable
     prior-year values (k=2, k=3), which degraded MAE in the parent's multi-year blend.
4. Clamp to [0, inf), ensure finite. Write to ./working/prediction.json.

Applicability: The single-year analogue is most beneficial for long-lag origins where
only 1-2 prior-year values are available (history starts 2022-10-01, so k=3 is often
missing). The geometric weighting in the parent provided little benefit over the single
best anchor and could bias the estimate toward an earlier, potentially different-amplitude
season.

Deviation: None from the planner direction.
"""

import json
import os
import math
import numpy as np
import pandas as pd


def find_value_near_date(df, target_date, tolerance_days=7):
    """Find value at target_date using exact match or within ±tolerance_days."""
    exact = df[df["date"] == target_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"])
    date_diffs = (df["date"] - target_date).abs()
    mask = date_diffs <= pd.Timedelta(days=tolerance_days)
    candidates = df[mask]
    if len(candidates) > 0:
        closest_idx = date_diffs[mask].idxmin()
        return float(df.loc[closest_idx, "admissions"])
    return None


def find_analogue_value(df, target_end_date):
    """Find the annual analogue value with full fallback chain."""
    analogue_date = target_end_date - pd.Timedelta(days=364)

    # Fallback 1: Exact match
    exact = df[df["date"] == analogue_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"])

    # Fallback 2: Closest date within ±7 days
    date_diffs = (df["date"] - analogue_date).abs()
    mask = date_diffs <= pd.Timedelta(days=7)
    candidates = df[mask]
    if len(candidates) > 0:
        closest_idx = date_diffs[mask].idxmin()
        return float(df.loc[closest_idx, "admissions"])

    # Fallback 3: Median of rows in same calendar month ±1 month of previous year
    target_month = target_end_date.month
    prev_year = target_end_date.year - 1
    months_in_range = set()
    for offset in [-1, 0, 1]:
        m = (target_month + offset - 1) % 12 + 1
        months_in_range.add(m)

    mask3 = (df["date"].dt.month.isin(months_in_range)) & (
        df["date"].dt.year == prev_year
    )
    candidates3 = df[mask3]
    if len(candidates3) > 0:
        return float(candidates3["admissions"].median())

    # Fallback 4: Median of last 52 rows
    last52 = df.tail(52)
    return float(last52["admissions"].median())


def fit_trend_extrapolate(df, target_end_date, max_window=6):
    """
    Fit OLS linear regression on last min(max_window, n) observations
    and extrapolate to target_end_date.
    Returns the extrapolated value (clamped to >= 0).
    If fewer than 3 observations, returns None.
    """
    n = len(df)
    window = min(max_window, n)
    if window < 3:
        return None

    recent = df.tail(window).reset_index(drop=True)
    dates = recent["date"].values
    values = recent["admissions"].values.astype(float)

    first_trend_date = pd.Timestamp(dates[0])
    target_ts = pd.Timestamp(target_end_date)

    # Week indices: 0-based from first observation
    x = np.array([(pd.Timestamp(d) - first_trend_date).days / 7.0 for d in dates])
    y = values

    # OLS: y = a + b*x
    x_mean = np.mean(x)
    y_mean = np.mean(y)
    Sxx = np.sum((x - x_mean) ** 2)
    Sxy = np.sum((x - x_mean) * (y - y_mean))

    if Sxx < 1e-12:
        # All x values identical (shouldn't happen with weekly data)
        return float(y[-1])

    b = Sxy / Sxx
    a = y_mean - b * x_mean

    # Extrapolate to target date
    x_target = (target_ts - first_trend_date).days / 7.0
    predicted = a + b * x_target

    if predicted < 0:
        predicted = 0.0

    return float(predicted)


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Handle empty history (should not occur given 83-138 rows)
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Compute lag between last observation and target
    last_observed_date = df["date"].iloc[-1]
    lag_days = (target_end_date - last_observed_date).days

    if lag_days <= 28:
        # Short-lag branch: trend-extrapolated seasonal ratio
        analogue_value = find_analogue_value(df, target_end_date)

        prior_year_date = last_observed_date - pd.Timedelta(days=364)
        prior_year_value = find_value_near_date(df, prior_year_date, tolerance_days=7)

        last_obs_value = float(df["admissions"].iloc[-1])

        # Try trend extrapolation
        trend_projected = fit_trend_extrapolate(df, target_end_date, max_window=6)

        if trend_projected is not None:
            current_level = trend_projected
        else:
            # Fallback: fewer than 3 observations, use last_obs_value
            current_level = last_obs_value

        if prior_year_value is not None and prior_year_value > 0:
            ratio = current_level / prior_year_value
            prediction = analogue_value * ratio
        else:
            prediction = analogue_value
    else:
        # Long-lag branch: single-year (k=1) analogue only
        anchor_date = target_end_date - pd.Timedelta(days=364)
        value = find_value_near_date(df, anchor_date, tolerance_days=7)

        if value is not None and math.isfinite(value) and value >= 0:
            prediction = value
        else:
            # Fallback to the full analogue chain
            prediction = find_analogue_value(df, target_end_date)

    # Ensure nonnegative and finite
    prediction = float(prediction)
    if not math.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```