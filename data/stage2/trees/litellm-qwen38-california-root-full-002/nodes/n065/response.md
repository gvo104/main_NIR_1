

```python
#!/usr/bin/env python3
"""
Holt-Winters weekly seasonal model for short-lag forecasting of weekly
California influenza hospital admissions.

Mechanism:
- Short-lag (gap <= 28 days):
  a) If len(series) >= 104 (two full 52-week seasonal cycles) and all values
     are positive, fit statsmodels.tsa.holtwinters.ExponentialSmoothing with
     trend='add', seasonal='mul', seasonal_periods=52,
     initialization_method='estimated'. Fit with method='L-BFGS-B' for
     deterministic optimization. Forecast h = round(gap_days / 7) periods
     ahead and take the last forecasted value.
  b) Fallback (len < 104, any non-positive value, fit failure, or non-finite
     result): use the parent's short-lag logic
     (0.6 * seasonal_ratio_fc + 0.4 * trend_fc).
- Long-lag (gap > 28 days): bounded current-amplitude adjusted annual
  analogue (same as parent).

Rationale: The parent's short-lag seasonal ratio uses only 2 data points from
last year (a single week-to-week ratio), which is highly volatile. With 104+
observations spanning over two years, Holt-Winters jointly estimates level,
trend, and seasonal factors, producing a more stable seasonal adjustment that
adapts to the full seasonal shape.

Control check: With 111 rows, last=2024-11-09 (142), target=2024-11-23:
  gap_days = 14, h = 2
  HW branch is taken (111 >= 104, all positive).
  Model fits and produces a finite nonnegative forecast.
"""

import json
import os
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def find_closest_value(df, target_date, max_days=21):
    """Find the admissions value in df closest to target_date within max_days.

    Returns None if no row is within max_days of target_date.
    """
    date_diffs = (df["date"] - target_date).abs()
    min_diff_idx = date_diffs.idxmin()
    min_diff = date_diffs.loc[min_diff_idx]
    if min_diff <= pd.Timedelta(days=max_days):
        return float(df.loc[min_diff_idx, "admissions"])
    return None


def parent_short_lag(df, target_end_date, last_date, last_admissions):
    """Parent's short-lag logic: seasonal ratio + trend blend."""
    # Compute trend component
    if len(df) >= 2:
        prev_admissions = float(df["admissions"].iloc[-2])
        trend_fc = last_admissions + 0.3 * (last_admissions - prev_admissions)
    else:
        trend_fc = last_admissions

    # Compute seasonal ratio component
    last_year_target = target_end_date - pd.Timedelta(days=364)
    last_year_current = last_date - pd.Timedelta(days=364)

    ly_target_val = find_closest_value(df, last_year_target, max_days=21)
    ly_current_val = find_closest_value(df, last_year_current, max_days=21)

    if (
        ly_target_val is not None
        and ly_current_val is not None
        and ly_current_val > 0
    ):
        ratio = ly_target_val / ly_current_val
        seasonal_fc = last_admissions * ratio
        forecast = 0.6 * seasonal_fc + 0.4 * trend_fc
    else:
        forecast = trend_fc

    return forecast


def holt_winters_forecast(series, h):
    """Fit Holt-Winters and forecast h periods ahead.

    Returns the forecast at horizon h (the last value), or None on failure.
    """
    try:
        model = ExponentialSmoothing(
            series,
            trend="add",
            seasonal="mul",
            seasonal_periods=52,
            initialization_method="estimated",
        )
        fitted = model.fit(method="L-BFGS-B")
        forecast_values = fitted.forecast(h)
        val = float(forecast_values[-1])
        if not np.isfinite(val):
            return None
        return val
    except Exception:
        return None


def main():
    # Read inputs
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Get last observation
    last_row = df.iloc[-1]
    last_date = last_row["date"]
    last_admissions = float(last_row["admissions"])

    gap_days = (target_end_date - last_date).days

    if gap_days <= 28:
        # Short-lag: try Holt-Winters first, fallback to parent logic
        forecast = None

        if len(df) >= 104:
            series = df["admissions"].values.astype(float)
            # Multiplicative seasonality requires strictly positive data
            if np.all(series > 0):
                h = max(1, round(gap_days / 7))
                forecast = holt_winters_forecast(series, h)

        # Fallback to parent's short-lag logic
        if forecast is None or not np.isfinite(forecast):
            forecast = parent_short_lag(
                df, target_end_date, last_date, last_admissions
            )
    else:
        # Long-lag: bounded current-amplitude adjusted annual analogue
        analogue_date = target_end_date - pd.Timedelta(days=364)
        date_diffs = (df["date"] - analogue_date).abs()
        min_diff_idx = date_diffs.idxmin()
        min_diff = date_diffs.loc[min_diff_idx]

        if min_diff <= pd.Timedelta(days=14):
            analogue = float(df.loc[min_diff_idx, "admissions"])
        else:
            analogue = None

        n = len(df)
        if n >= 4:
            current_anchor = float(df["admissions"].iloc[-4:].median())
        elif n >= 1:
            current_anchor = last_admissions
        else:
            current_anchor = 0.0

        prior_current_date = last_date - pd.Timedelta(days=364)
        prior_current = find_closest_value(df, prior_current_date, max_days=28)

        if analogue is not None and prior_current is not None and prior_current > 0:
            scale = min(1.5, max(0.7, current_anchor / prior_current))
            adjusted = analogue * scale
            forecast = 0.75 * adjusted + 0.25 * current_anchor
        elif analogue is not None:
            forecast = analogue
        else:
            forecast = current_anchor

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = max(0.0, last_admissions)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```