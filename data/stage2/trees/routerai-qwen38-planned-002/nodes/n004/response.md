

```python
"""Weighted 3-harmonic Fourier regression with exponential recency decay, blended with seasonal naive. The Fourier model captures the smooth seasonal curve and recent magnitude using all available data, while the seasonal naive provides a local anchor at the 52-week reference. Blending (0.6/0.4) improves accuracy over either alone, especially at origins where the 52-week reference is imprecise or the seasonal shape deviates from a single-point lookup."""

import json
from pathlib import Path
import numpy as np
import pandas as pd


def _doy(ts):
    """Continuous day-of-year in [0, 365.25)."""
    year_start = ts.replace(month=1, day=1)
    return (ts - year_start).days


def _build_X(doy, n_harmonics):
    """Fourier design matrix: [1, sin, cos, sin(2x), cos(2x), ...]."""
    n = len(doy)
    X = np.ones((n, 1 + 2 * n_harmonics))
    for k in range(1, n_harmonics + 1):
        X[:, 2 * k - 1] = np.sin(2 * np.pi * k * doy / 365.25)
        X[:, 2 * k] = np.cos(2 * np.pi * k * doy / 365.25)
    return X


def _fourier_pred(history, task, n_harmonics=3, half_life=182.0):
    target_end = pd.Timestamp(task["target_end_date"])
    issue_date = pd.Timestamp(task["issue_date"])
    dates = pd.DatetimeIndex(history["date"].values)
    values = history["admissions"].values.astype(float)

    if len(values) == 0:
        return 0.0

    doy_obs = np.array([_doy(d) for d in dates], dtype=float)
    doy_target = float(_doy(target_end))

    X = _build_X(doy_obs, n_harmonics)
    x_t = _build_X(np.array([doy_target]), n_harmonics)[0]

    # Exponential recency weights based on age relative to issue_date
    ages = (issue_date - dates).days.values.astype(float)
    ages = np.maximum(ages, 0.0)
    w = np.exp(-ages / half_life)
    w = w / w.sum()

    # Weighted least squares with tiny ridge for stability
    WX = X * w[:, None]
    A = X.T @ WX + 1e-8 * np.eye(X.shape[1])
    b = X.T @ (w * values)
    beta = np.linalg.solve(A, b)

    return max(0.0, float(x_t @ beta))


def _seasonal_naive(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    seasonal_ref = target_end - pd.Timedelta(days=364)
    dates = pd.DatetimeIndex(history["date"].values)
    values = history["admissions"].values.astype(float)

    if len(values) == 0:
        return 0.0

    day_diffs = np.abs((dates - seasonal_ref).days).values
    k = min(3, len(values))
    top_k = np.argsort(day_diffs)[:k]
    w = np.exp(-day_diffs[top_k] / 14.0)
    return max(0.0, float(np.average(values[top_k], weights=w)))


def forecast(history, task):
    f_pred = _fourier_pred(history, task)
    s_pred = _seasonal_naive(history, task)
    # Blend: Fourier provides smooth seasonal shape + recent level;
    # seasonal naive anchors to the exact 52-week reference point.
    pred = 0.60 * f_pred + 0.40 * s_pred
    return max(0.0, float(pred))


history = pd.read_csv("input/history.csv", parse_dates=["date"])
task = json.loads(Path("input/task.json").read_text())
prediction = float(forecast(history, task))
Path("working").mkdir(exist_ok=True)
Path("working/prediction.json").write_text(
    json.dumps({"prediction": prediction}, allow_nan=False)
)
```