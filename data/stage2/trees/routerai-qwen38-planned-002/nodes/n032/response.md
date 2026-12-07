

```python
"""Damped Holt-Winters exponential smoothing with 52-week additive seasonality.
Fits statsmodels ExponentialSmoothing on the full reindexed history to jointly
estimate level, damped trend, and seasonal component. The damped trend prevents
over-extrapolation over forecast horizons up to 29 weeks. Falls back to a robust
seasonal-naive method (circular kernel smoothed indices) if the fit fails."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def fallback_forecast(history, task):
    """Robust seasonal-naive fallback using circular kernel smoothing."""
    target_end = pd.Timestamp(task["target_end_date"])
    dates = pd.DatetimeIndex(history["date"].values)
    values = history["admissions"].values.astype(float)

    if len(values) == 0:
        return 0.0

    iso_weeks = dates.isocalendar().week.values.astype(int)
    target_week = int(target_end.isocalendar().week)

    overall_median = np.median(values)
    if overall_median <= 0:
        return max(0.0, float(values[-1]))

    iso_weeks_mapped = np.where(iso_weeks == 53, 1, iso_weeks)
    target_week_mapped = 1 if target_week == 53 else target_week

    raw_idx = np.full(52, np.nan)
    for wk in range(1, 53):
        mask = iso_weeks_mapped == wk
        if mask.sum() > 0:
            raw_idx[wk - 1] = float(np.median(values[mask]) / overall_median)

    kernel = np.array([0.1, 0.2, 0.4, 0.2, 0.1])
    smoothed = np.full(52, np.nan)

    for i in range(52):
        num = 0.0
        den = 0.0
        for d in range(-2, 3):
            neighbor = (i + d) % 52
            if not np.isnan(raw_idx[neighbor]):
                w = kernel[d + 2]
                num += w * raw_idx[neighbor]
                den += w
        if den > 0:
            smoothed[i] = num / den
        else:
            smoothed[i] = 1.0

    deseasonalized = np.empty(len(values))
    for i in range(len(values)):
        wk = int(iso_weeks_mapped[i]) - 1
        idx = smoothed[wk]
        if np.isnan(idx) or idx <= 0:
            idx = 1.0
        deseasonalized[i] = values[i] / idx

    n = len(values)
    k = min(10, n)
    if n < 3:
        level = deseasonalized[-1]
    else:
        level = np.median(deseasonalized[-k:])

    idx_target = smoothed[target_week_mapped - 1]
    if np.isnan(idx_target):
        idx_target = 1.0

    prediction = float(level * idx_target)
    return max(0.0, prediction)


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    dates = pd.DatetimeIndex(history["date"].values)
    values = history["admissions"].values.astype(float)

    if len(values) == 0:
        return 0.0

    # Build complete weekly index from first observation to target_end_date
    start = dates.min()
    full_index = pd.date_range(start=start, end=target_end, freq='7D')

    # Reindex onto complete weekly grid and interpolate any gaps
    series = pd.Series(values, index=dates).reindex(full_index)
    series = series.interpolate(method='linear', limit_direction='both')
    series = series.dropna()

    if len(series) < 2:
        return max(0.0, float(values[-1]))

    # Compute forecast horizon in weeks from last observation to target
    last_obs_date = dates.max()
    steps_ahead = (target_end - last_obs_date).days // 7
    if steps_ahead < 1:
        steps_ahead = 1

    # Primary: Damped Holt-Winters with additive trend and 52-week seasonality
    try:
        model = ExponentialSmoothing(
            series,
            trend='add',
            seasonal='add',
            seasonal_periods=52,
            damped_trend=True,
            initialization_method='estimated'
        )
        fitted = model.fit()
        fc = fitted.forecast(steps_ahead)
        pred = float(fc.iloc[-1])

        if np.isfinite(pred) and pred >= 0:
            return pred
    except Exception:
        pass

    # Fallback: robust seasonal-naive with circular kernel smoothing
    return fallback_forecast(history, task)


history = pd.read_csv("input/history.csv", parse_dates=["date"])
task = json.loads(Path("input/task.json").read_text())
prediction = float(forecast(history, task))
Path("working").mkdir(exist_ok=True)
Path("working/prediction.json").write_text(
    json.dumps({"prediction": prediction}, allow_nan=False)
)
```