

```python
"""Trend-corrected seasonal naive with multiplicative level adjustment.
Extends the parent's horizon-aware blend by adjusting the 52-weeks-back
seasonal reference with a log-linear trend estimated from the last 13
observations. The trend corrects for secular level shifts between the
reference period and the target, reducing bias when admissions are
trending. The multiplicative adjustment is capped to [0.5, 2.0] for
robustness. Deviation: added R-squared threshold (0.3) and multiplicative
cap beyond the direction's specification."""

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


def _estimate_trend(values, max_window=13):
    """Estimate weekly log-linear trend from last max_window observations."""
    k = min(max_window, len(values))
    if k < 4:
        return 0.0
    recent = values[-k:]
    if np.any(recent <= 0):
        return 0.0
    log_vals = np.log(recent)
    x = np.arange(k, dtype=float)
    if np.std(log_vals) < 1e-10:
        return 0.0
    x_mean = x.mean()
    y_mean = log_vals.mean()
    ss_xx = np.sum((x - x_mean) ** 2)
    ss_xy = np.sum((x - x_mean) * (log_vals - y_mean))
    if ss_xx < 1e-10:
        return 0.0
    beta = ss_xy / ss_xx
    y_hat = y_mean + beta * (x - x_mean)
    ss_res = np.sum((log_vals - y_hat) ** 2)
    ss_tot = np.sum((log_vals - y_mean) ** 2)
    if ss_tot < 1e-10:
        return 0.0
    r_squared = 1.0 - ss_res / ss_tot
    if r_squared < 0.3:
        return 0.0
    return beta


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    dates = pd.DatetimeIndex(history["date"].values)
    values = history["admissions"].values.astype(float)
    n = len(values)

    if n == 0:
        return 0.0
    if n < 4:
        return max(0.0, float(values[-1]))

    h = (target_end - dates[-1]).days / 7.0
    persistence_pred = float(values[-1])
    seasonal_pred, dist_s = _seasonal_pred(dates, values, target_end)

    if h <= 1.5:
        return max(0.0, persistence_pred)
    if h > 20 and dist_s > 60:
        return max(0.0, persistence_pred)

    beta = _estimate_trend(values)
    trend_factor = np.exp(beta * h)
    trend_factor = np.clip(trend_factor, 0.5, 2.0)
    seasonal_adj = seasonal_pred * trend_factor

    conf_p = np.exp(-h / 6.0)
    conf_s = np.exp(-dist_s / 14.0) * np.exp(-h / 20.0)

    if conf_p + conf_s < 1e-6:
        return max(0.0, persistence_pred)

    forecast_val = (conf_p * persistence_pred + conf_s * seasonal_adj) / (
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