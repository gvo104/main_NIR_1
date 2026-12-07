

```python
"""Multiplicative seasonal ratio model with smoothed seasonal profile.
Estimates a full 53-week seasonal index from all available years using per-week
medians normalized by the overall median, smooths it with a circular 5-week
moving average, and forecasts via level * index[target_week] / index[last_week].
Blends with persistence using horizon-decay confidence weights. This replaces
the parent's noisy single-point seasonal estimate (top-3 near 52w back) with a
full smoothed profile that averages out year-to-year noise while preserving
current magnitude. Deviation: missing weeks default to neutral index 1.0."""

import json
from pathlib import Path
import numpy as np
import pandas as pd


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    dates = pd.DatetimeIndex(history["date"].values)
    values = history["admissions"].values.astype(float)
    n = len(values)

    if n == 0:
        return 0.0
    if n < 4:
        return max(0.0, float(values[-1]))

    # Horizon in weeks
    h = (target_end - dates[-1]).days / 7.0

    # Persistence predictor
    persistence_pred = float(values[-1])

    # Very short horizon: persistence is best
    if h <= 1.5:
        return max(0.0, persistence_pred)

    # ISO week numbers (1-53)
    iso_weeks = dates.isocalendar().week.values.astype(int)
    target_week = int(target_end.isocalendar().week)
    last_week = int(dates[-1].isocalendar().week)

    # Overall median for normalization
    overall_median = np.median(values)
    if overall_median < 1e-6:
        return max(0.0, persistence_pred)

    # Build seasonal index: median per ISO week / overall median
    seasonal_idx = np.ones(54)  # 1-indexed, index 0 unused
    for w in range(1, 54):
        mask = iso_weeks == w
        if np.any(mask):
            seasonal_idx[w] = np.median(values[mask]) / overall_median

    # Circular 5-week centered moving average for smoothing
    smoothed = np.ones(54)
    for w in range(1, 54):
        window = []
        for offset in range(-2, 3):
            ww = ((w + offset - 1) % 53) + 1
            window.append(seasonal_idx[ww])
        smoothed[w] = np.mean(window)

    # Current level: median of last min(13, n) observations
    level = np.median(values[-min(13, n):])

    # Seasonal ratio forecast
    idx_target = smoothed[target_week]
    idx_last = smoothed[last_week]

    if idx_last < 1e-6:
        seasonal_ratio_pred = persistence_pred
    else:
        seasonal_ratio_pred = level * idx_target / idx_last

    # Confidence weights: persistence decays faster than seasonal
    conf_p = np.exp(-h / 6.0)
    conf_s = np.exp(-h / 15.0)

    if conf_p + conf_s < 1e-6:
        return max(0.0, persistence_pred)

    forecast_val = (conf_p * persistence_pred + conf_s * seasonal_ratio_pred) / (
        conf_p + conf_s
    )
    return max(0.0, float(forecast_val))


history = pd.read_csv("input/history.csv", parse_dates=["date"])
task = json.loads(Path("input/task.json").read_text())
prediction = float(forecast(history, task))
Path("working").mkdir(exist_ok=True)
Path("working/prediction.json").write_text(
    json.dumps({"prediction": prediction}, allow_nan=False)
)
```