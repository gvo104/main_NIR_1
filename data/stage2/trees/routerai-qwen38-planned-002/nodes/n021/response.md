

```python
"""Linear trend with seasonal residual averaging. Fits OLS linear trend to capture level drift, then adds a seasonally-weighted average of residuals from observations near the target week-of-year. This directly models the two dominant components (level and seasonal position) without the parent's backtest-weighting misalignment that dilutes signal when the forecast horizon is long."""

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
    if n < 6:
        return max(0.0, float(values[-1]))

    # Time index in weeks from first observation
    date_0 = dates[0]
    t = (dates - date_0).days.values / 7.0

    # Fit OLS linear trend: y = a + b*t
    A = np.vstack([np.ones(n), t]).T
    coeffs, _, _, _ = np.linalg.lstsq(A, values, rcond=None)
    a, b = coeffs

    # Residuals
    residuals = values - (a + b * t)

    # Target time in weeks
    t_target = (target_end - date_0).days / 7.0

    # ISO week-of-year for target and each observation
    woy_target = target_end.isocalendar().week
    woys = np.array([d.isocalendar().week for d in dates], dtype=int)

    # Circular week-of-year distance (1-52 scale)
    d = np.abs(woys - woy_target)
    d = np.minimum(d, 52 - d)

    # Select observations within 3 weeks of target Woy; expand if too few
    mask = d <= 3
    if mask.sum() < 2:
        mask = d <= 6
    if mask.sum() < 2:
        mask = d <= 10

    if mask.sum() == 0:
        # No seasonal matches; pure trend extrapolation
        pred = a + b * t_target
    else:
        # Exponentially weighted average of seasonal residuals
        w = np.exp(-d[mask].astype(float) / 3.0)
        avg_r = np.average(residuals[mask], weights=w)
        pred = (a + b * t_target) + avg_r

    return max(0.0, float(pred))


history = pd.read_csv("input/history.csv", parse_dates=["date"])
task = json.loads(Path("input/task.json").read_text())
prediction = float(forecast(history, task))
Path("working").mkdir(exist_ok=True)
Path("working/prediction.json").write_text(
    json.dumps({"prediction": prediction}, allow_nan=False)
)
```