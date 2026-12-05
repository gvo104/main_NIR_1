

```python
"""Short-span EWMA level with seasonally-weighted additive offset.
Uses EWMA(span=3, alpha=0.5) for a robust local level estimate, then adds a
seasonally-weighted average of residuals (observations minus their local EWMA)
from the same week-of-year to correct for seasonal position. This avoids the
global-trend confound that biased the parent's OLS slope over long gaps."""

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

    # Short EWMA with span=3 (alpha = 2/(3+1) = 0.5)
    alpha = 2.0 / (3 + 1)
    ewma = np.empty(n)
    ewma[0] = values[0]
    for i in range(1, n):
        ewma[i] = alpha * values[i] + (1 - alpha) * ewma[i - 1]

    # Current level = EWMA at last index
    current_level = ewma[-1]

    # ISO week-of-year for target
    woy_target = target_end.isocalendar().week

    # Circular week-of-year distance (1-52 scale)
    woys = np.array([d.isocalendar().week for d in dates], dtype=int)
    d = np.abs(woys - woy_target)
    d = np.minimum(d, 52 - d)

    # Select observations within distance <= 4; expand if too few
    mask = d <= 4
    if mask.sum() < 2:
        mask = d <= 8
    if mask.sum() < 2:
        mask = d <= 12

    # Local residuals: deviation from local level
    residuals = values - ewma

    # Exponentially weighted average of seasonal residuals
    if mask.sum() == 0:
        seasonal_offset = 0.0
    else:
        w = np.exp(-d[mask].astype(float) / 3.0)
        seasonal_offset = np.average(residuals[mask], weights=w)

    # Forecast = current level + seasonal offset
    pred = current_level + seasonal_offset

    return max(0.0, float(pred))


history = pd.read_csv("input/history.csv", parse_dates=["date"])
task = json.loads(Path("input/task.json").read_text())
prediction = float(forecast(history, task))
Path("working").mkdir(exist_ok=True)
Path("working/prediction.json").write_text(
    json.dumps({"prediction": prediction}, allow_nan=False)
)
```