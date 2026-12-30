

```python
"""
Short-lag Holt-Winters with parent seasonal-naive fallback for weekly Illinois influenza hospital admissions.

Mechanism:
  - Read history.csv and task.json. Parse target_end_date.
  - Sort history by date, deduplicate.
  - Compute horizon_days = (target_end_date - last_date).days.
  - If horizon_days <= 0: output last value.
  - If horizon_days <= 21 (short-lag branch):
    - Build a complete W-SAT grid from first to last date.
    - Reindex admissions, linear-interpolate missing, ffill, clip at 0.
    - If n_obs >= 105: fit ExponentialSmoothing(trend='add', seasonal='add', seasonal_periods=52, initialization_method='estimated').
    - Otherwise: fit ExponentialSmoothing(trend='add', damped_trend=True, initialization_method='estimated').
    - Take forecast(steps)[-1] where steps = horizon_days // 7.
    - If steps <= 0 or fitting fails: use last value.
  - If horizon_days > 21 (long-lag branch):
    - Use parent's multi-week YoY seasonal naive:
      - target_ly = target_end_date - 364 days.
      - Find anchor = nearest date within 7 days in history.
      - For last min(4, n_obs) rows: compute ly_date = obs_date - 364, find nearest within 7 days, keep ratio = obs/ly only when ly > 0.
      - scale = mean(kept ratios) or 1.0.
      - forecast = anchor * scale.
      - If anchor missing: use damped-trend fallback.
  - Clamp to max(0, forecast) and write finite nonnegative prediction.

Applicability:
  - For short-lag origins (horizon <= 21 days), Holt-Winters captures the current level/trend
    and the learned 52-week seasonal phase, which is more responsive than a pure YoY ratio.
  - For long-lag origins (horizon > 21 days), the multi-week YoY seasonal naive provides
    a robust seasonal estimate that doesn't rely on short-term trend extrapolation.

Deviation from planner:
  - None material. The implementation follows the planner's instructions directly.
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


def holt_winters_short_lag(history, target_end_date):
    """Holt-Winters for short-lag origins (horizon <= 21 days)."""
    first_date = history["date"].iloc[0]
    last_date = history["date"].iloc[-1]
    horizon_days = (target_end_date - last_date).days

    if horizon_days <= 0:
        return float(history["admissions"].iloc[-1])

    steps = horizon_days // 7
    if steps <= 0:
        return float(history["admissions"].iloc[-1])

    # Build complete W-SAT grid
    full_range = pd.date_range(start=first_date, end=last_date, freq="W-SAT")
    series = history.set_index("date")["admissions"].reindex(full_range)
    series = series.interpolate(method="linear", limit_direction="both")
    series = series.ffill()
    series = series.clip(lower=0)

    y = series.values.astype(float)
    n_obs = len(y)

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
            try:
                model = ExponentialSmoothing(
                    y, trend="add", damped_trend=True, initialization_method="estimated"
                )
                fit = model.fit()
                forecast = float(fit.forecast(steps)[-1])
            except Exception:
                forecast = float(y[-1])
    else:
        try:
            model = ExponentialSmoothing(
                y, trend="add", damped_trend=True, initialization_method="estimated"
            )
            fit = model.fit()
            forecast = float(fit.forecast(steps)[-1])
        except Exception:
            forecast = float(y[-1])

    return max(0.0, forecast)


def seasonal_naive_long_lag(history, target_end_date):
    """Multi-week YoY seasonal naive for long-lag origins (horizon > 21 days)."""
    target_last_year = target_end_date - pd.Timedelta(days=364)
    anchor = find_closest_value(history, target_last_year, tolerance_days=7)

    if anchor is None:
        # Fallback to damped trend
        first_date = history["date"].iloc[0]
        last_date = history["date"].iloc[-1]
        full_range = pd.date_range(start=first_date, end=last_date, freq="W-SAT")
        series = history.set_index("date")["admissions"].reindex(full_range)
        series = series.interpolate(method="linear", limit_direction="both")
        series = series.ffill()
        series = series.clip(lower=0)
        y = series.values.astype(float)
        steps = max(1, (target_end_date - last_date).days // 7)
        try:
            model = ExponentialSmoothing(
                y, trend="add", damped_trend=True, initialization_method="estimated"
            )
            fit = model.fit()
            forecast = float(fit.forecast(steps)[-1])
        except Exception:
            forecast = float(y[-1])
        return max(0.0, forecast)

    n_ratio_weeks = min(4, len(history))
    recent = history.iloc[-n_ratio_weeks:]

    ratios = []
    for _, row in recent.iterrows():
        obs_date = row["date"]
        obs_value = float(row["admissions"])
        ly_date = obs_date - pd.Timedelta(days=364)
        ly_value = find_closest_value(history, ly_date, tolerance_days=7)
        if ly_value is not None and ly_value > 0:
            ratios.append(obs_value / ly_value)

    scale = float(np.mean(ratios)) if ratios else 1.0
    forecast = anchor * scale

    return max(0.0, forecast)


def main():
    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    os.makedirs("./working", exist_ok=True)

    history = (
        history.sort_values("date")
        .drop_duplicates(subset="date", keep="last")
        .reset_index(drop=True)
    )

    n_obs = len(history)

    if n_obs == 0:
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    last_date = history["date"].iloc[-1]
    horizon_days = (target_end_date - last_date).days

    if horizon_days <= 0:
        forecast = float(history["admissions"].iloc[-1])
    elif horizon_days <= 21:
        forecast = holt_winters_short_lag(history, target_end_date)
    else:
        forecast = seasonal_naive_long_lag(history, target_end_date)

    forecast = max(0.0, float(forecast))

    if not np.isfinite(forecast):
        forecast = 0.0

    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(forecast)}, f)


if __name__ == "__main__":
    main()
```