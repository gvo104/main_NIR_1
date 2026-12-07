

```python
"""Horizon-aware confidence-blended persistence and seasonal naive.
Instead of backtest-weighted ensembles (which measure 1-step skill), this
directly encodes how forecast confidence should decay with horizon.
Persistence confidence decays over ~6 weeks; seasonal confidence depends
on data proximity to the 52-week-back reference AND the horizon.
Deviation: seasonal estimate uses top-3 weighted average for robustness."""

import json
from pathlib import Path
import numpy as np
import pandas as pd


def _seasonal_pred(dates, values, target_date):
    """Weighted avg of top-3 observations nearest to 52 weeks before target_date."""
    ref = target_date - pd.Timedelta(days=364)
    diffs = np.abs((dates - ref).days.values)
    if len(diffs) == 0:
        return float(values[-1]), 90.0
    k = min(3, len(diffs))
    top_k = np.argsort(diffs, kind="stable")[:k]
    dist_s = float(diffs[top_k[0]])
    if dist_s > 90.0:
        return float(values[-1]), 90.0
    w = np.exp(-diffs[top_k] / 14.0)
    pred = float(np.average(values[top_k], weights=w))
    return pred, dist_s


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    dates = pd.DatetimeIndex(history["date"].values)
    values = history["admissions"].values.astype(float)
    n = len(values)

    if n == 0:
        return 0.0
    if n < 4:
        return max(0.0, float(values[-1]))

    # Horizon in weeks (fractional)
    h = (target_end - dates[-1]).days / 7.0

    # Persistence predictor
    persistence_pred = float(values[-1])

    # Seasonal predictor
    seasonal_pred, dist_s = _seasonal_pred(dates, values, target_end)

    # Edge cases from direction
    if h <= 1.5:
        return max(0.0, persistence_pred)
    if h > 20 and dist_s > 60:
        return max(0.0, persistence_pred)

    # Confidence weights
    conf_p = np.exp(-h / 6.0)
    conf_s = np.exp(-dist_s / 14.0) * np.exp(-h / 20.0)

    if conf_p + conf_s < 1e-6:
        return max(0.0, persistence_pred)

    forecast_val = (conf_p * persistence_pred + conf_s * seasonal_pred) / (conf_p + conf_s)
    return max(0.0, float(forecast_val))


history = pd.read_csv("input/history.csv", parse_dates=["date"])
task = json.loads(Path("input/task.json").read_text())
prediction = float(forecast(history, task))
Path("working").mkdir(exist_ok=True)
Path("working/prediction.json").write_text(
    json.dumps({"prediction": prediction}, allow_nan=False)
)
```