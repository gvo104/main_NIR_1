

```python
"""
Ratio-trend convex blend for weekly US influenza hospital admissions.

Mechanism:
- When the last observation is within 28 days of target_end_date (short-lag branch),
  compute two component forecasts and blend them:
    1. Ratio forecast (weight 0.7): (last_val / py_last) * py_target, where
       py_last is the observation closest to (last_date - 364d) within 21 days,
       and py_target is the observation closest to (target_end_date - 364d)
       within 21 days. This captures prior-year seasonal shape.
    2. Damped linear trend (weight 0.3): last_val + 0.5 * slope * horizon_weeks,
       where slope is computed from the last 3 observations over their calendar
       span, and horizon_weeks = gap_days / 7. This captures current momentum.
  The blend is: 0.7 * ratio_forecast + 0.3 * trend_forecast.
- If the ratio is invalid (missing prior-year matches, zero denominator), use
  the trend forecast alone.
- If the trend is also invalid (fewer than 3 points, non-finite slope), fall
  back to a recency-weighted multi-year seasonal average.
- When gap_days > 28 or len(df) < 2, use the seasonal fallback directly.
- Final safety: clamp to [0, inf).

This improves on the parent (ratio-only with trend fallback) by always
incorporating the momentum signal via the trend component, hedging against
cases where the current season's pace differs from the prior year.
"""

import json
import os
import numpy as np
import pandas as pd


def seasonal_fallback(df, target_end_date):
    """Recency-weighted multi-year seasonal average (up to 3 prior years)."""
    target_iso = target_end_date.isocalendar()
    tw = int(target_iso[1])  # ISO week number
    ty = int(target_iso[0])  # ISO year

    years_found = []  # list of (year, value), most recent first

    for Y in range(ty - 1, ty - 4, -1):
        # Compute the Saturday of ISO week tw in ISO year Y
        jan4 = pd.Timestamp(year=Y, month=1, day=4)
        monday_week1 = jan4 - pd.Timedelta(days=jan4.dayofweek)
        saturday_target_week = monday_week1 + pd.Timedelta(weeks=tw - 1, days=5)

        # Find closest observation in history
        date_diffs = (df["date"] - saturday_target_week).abs()
        min_diff = date_diffs.min()

        if min_diff <= pd.Timedelta(days=21):
            closest_idx = date_diffs.idxmin()
            value_Y = float(df.loc[closest_idx, "admissions"])
            years_found.append((Y, value_Y))

    # Fallback: persistence if no years found
    if not years_found:
        return float(df["admissions"].iloc[-1])

    # Compute recency weights: most recent year gets 1.0, next 0.7, next 0.49
    values = np.array([v for _, v in years_found], dtype=np.float64)
    weights = np.array([0.7**i for i in range(len(years_found))], dtype=np.float64)

    return float(np.sum(weights * values) / np.sum(weights))


def damped_trend(df, target_end_date):
    """Damped linear trend from last 3 observations with 0.5 damping factor.
    Returns (forecast, valid) where valid indicates if the trend was computable."""
    last_date = df["date"].iloc[-1]
    last_val = float(df["admissions"].iloc[-1])
    gap_days = (target_end_date - last_date).days

    if len(df) < 3:
        return last_val, False

    last3 = df.tail(3)
    first_date = last3["date"].iloc[0]
    first_val = float(last3["admissions"].iloc[0])

    weeks_span = (last_date - first_date).days / 7.0
    horizon_weeks = gap_days / 7.0

    if weeks_span > 0 and np.isfinite(weeks_span) and np.isfinite(horizon_weeks):
        slope = (last_val - first_val) / weeks_span
        if np.isfinite(slope):
            forecast = last_val + 0.5 * slope * horizon_weeks
            if np.isfinite(forecast) and forecast >= 0:
                return float(forecast), True

    # If trend fails, use seasonal fallback
    return seasonal_fallback(df, target_end_date), False


def find_prior_year_value(df, anchor_date, max_days=21):
    """Find the observation closest to anchor_date within max_days. Returns value or None."""
    date_diffs = (df["date"] - anchor_date).abs()
    min_diff = date_diffs.min()

    if min_diff <= pd.Timedelta(days=max_days):
        closest_idx = date_diffs.idxmin()
        return float(df.loc[closest_idx, "admissions"])

    return None


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = pd.Timestamp(task.get("issue_date", task["target_end_date"]))

    # Read and filter history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Keep only observations published by issue_date and before target_end_date
    df = df[(df["date"] <= issue_date) & (df["date"] < target_end_date)].reset_index(
        drop=True
    )

    if df.empty:
        forecast = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_val = float(df["admissions"].iloc[-1])
        gap_days = (target_end_date - last_date).days

        if gap_days > 28 or len(df) < 2:
            # Stale data or insufficient observations: use seasonal fallback
            forecast = seasonal_fallback(df, target_end_date)
        else:
            # Short-lag branch: compute both ratio and trend, then blend

            # --- Ratio forecast ---
            py_last_anchor = last_date - pd.Timedelta(days=364)
            py_last = find_prior_year_value(df, py_last_anchor, max_days=21)

            py_target_anchor = target_end_date - pd.Timedelta(days=364)
            py_target = find_prior_year_value(df, py_target_anchor, max_days=21)

            ratio_valid = False
            ratio_forecast = None

            if py_last is not None and py_target is not None and py_last > 0:
                ratio = last_val / py_last
                ratio_forecast = ratio * py_target
                if np.isfinite(ratio_forecast) and ratio_forecast >= 0:
                    ratio_valid = True

            # --- Damped trend forecast ---
            trend_forecast, trend_valid = damped_trend(df, target_end_date)

            # --- Blend ---
            if ratio_valid and trend_valid:
                forecast = 0.7 * ratio_forecast + 0.3 * trend_forecast
            elif ratio_valid:
                forecast = ratio_forecast
            elif trend_valid:
                forecast = trend_forecast
            else:
                # Both invalid: use seasonal fallback
                forecast = seasonal_fallback(df, target_end_date)

    # Final safety: ensure finite and nonnegative
    if not np.isfinite(forecast):
        forecast = 0.0
    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```