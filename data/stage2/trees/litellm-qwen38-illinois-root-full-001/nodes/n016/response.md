

```python
"""
Seasonal Naive with YoY Peak Scaling for weekly Illinois influenza hospital admissions.

Mechanism:
  - Read history.csv and task.json. Parse target_end_date.
  - Sort history by date, deduplicate.
  - Identify last_obs_date and last_obs_value from the final row.
  - Compute target_last_year = target_end_date - 364 days.
  - Find the row in history whose date is closest to target_last_year (within +/- 7 days); call its value ly_target.
  - Compute ref_last_year = last_obs_date - 364 days.
  - Find the row closest to ref_last_year (within +/- 7 days); call its value ly_ref.
  - If ly_ref > 0: scale = last_obs_value / ly_ref. Else: scale = 1.0.
  - forecast = ly_target * scale.
  - Fallback: if ly_target is not found (no row within 7 days of target_last_year), use Holt-Winters.
  - Clamp forecast to >= 0.
  - Write to ./working/prediction.json.

Applicability:
  - For long-lag origins (161-203 days), the YoY scaling captures the year-to-year flu intensity
    shift that a parametric seasonal model may under- or over-estimate when extrapolating 23-29 weeks.
  - For short-lag origins, the approach degenerates to a seasonal naive (last year's value at the
    target date scaled by the recent YoY ratio), which is still a reasonable baseline.

Deviation from planner:
  - The planner's check confirms 364-day (52-week) offsets are correct for weekly data.
  - The +/- 7 day tolerance ensures robustness to minor date misalignments.
"""

import json
import os
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def find_closest_value(history, target_date, tolerance_days=7):
    """Find the admissions value in history closest to target_date within tolerance.
    
    Returns None if no row is within the tolerance window.
    """
    diffs = (history["date"] - target_date).abs()
    min_diff = diffs.min()
    if min_diff <= pd.Timedelta(days=tolerance_days):
        idx = diffs.idxmin()
        return float(history.loc[idx, "admissions"])
    return None


def holt_winters_fallback(history, target_end_date):
    """Parent's Holt-Winters approach used as fallback when seasonal naive is unavailable."""
    first_date = history["date"].iloc[0]
    last_date = history["date"].iloc[-1]

    full_range = pd.date_range(start=first_date, end=last_date, freq="W-SAT")
    series = history.set_index("date")["admissions"].reindex(full_range)
    series = series.interpolate(method="linear", limit_direction="both")
    series = series.ffill()

    y = series.values.astype(float)
    n_obs = len(y)
    steps = (target_end_date - last_date).days // 7

    if steps <= 0:
        return float(y[-1])

    if n_obs >= 105:
        try:
            model = ExponentialSmoothing(
                y,
                trend="add",
                seasonal="add",
                seasonal_periods=52,
                initialization_method="estimated",
            )
            fit = model.fit()
            forecast = float(fit.forecast(steps)[-1])
        except Exception:
            model = ExponentialSmoothing(
                y, trend="add", damped_trend=True, initialization_method="estimated"
            )
            fit = model.fit()
            forecast = float(fit.forecast(steps)[-1])
    else:
        model = ExponentialSmoothing(
            y, trend="add", damped_trend=True, initialization_method="estimated"
        )
        fit = model.fit()
        forecast = float(fit.forecast(steps)[-1])

    return max(0.0, forecast)


def main():
    # Read inputs
    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Ensure output directory exists
    os.makedirs("./working", exist_ok=True)

    # Sort by date and remove potential duplicates (keep last)
    history = (
        history.sort_values("date")
        .drop_duplicates(subset="date", keep="last")
        .reset_index(drop=True)
    )

    last_obs_date = history["date"].iloc[-1]
    last_obs_value = float(history["admissions"].iloc[-1])

    # Compute target_last_year = target_end_date - 364 days
    target_last_year = target_end_date - pd.Timedelta(days=364)

    # Find ly_target: value from last year near the target date
    ly_target = find_closest_value(history, target_last_year, tolerance_days=7)

    if ly_target is None:
        # Fallback: history too short to cover last year's target date
        forecast = holt_winters_fallback(history, target_end_date)
    else:
        # Compute ref_last_year = last_obs_date - 364 days
        ref_last_year = last_obs_date - pd.Timedelta(days=364)

        # Find ly_ref: value from last year near the last observation date
        ly_ref = find_closest_value(history, ref_last_year, tolerance_days=7)

        if ly_ref is not None and ly_ref > 0:
            scale = last_obs_value / ly_ref
        else:
            # No valid reference from last year; use unscaled seasonal naive
            scale = 1.0

        forecast = ly_target * scale

    # Clamp to nonnegative
    forecast = max(0.0, forecast)

    # Write output
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(forecast)}, f)


if __name__ == "__main__":
    main()
```