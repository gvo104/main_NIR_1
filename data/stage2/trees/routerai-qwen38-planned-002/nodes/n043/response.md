

```python
"""Multiplicative seasonal ratio anchored to last observation. Scales the last
observed value by a damped ratio of two seasonal anchors: the observation
nearest 52 weeks before target_end_date divided by the observation nearest 52
weeks before the last observation's date. This corrects for seasonal position
without fitting a global trend, avoiding the slope bias that made the parent's
OLS approach worse than pure persistence (MAE 10836 vs 6332). Damping toward
1.0 prevents extreme ratios from amplifying error."""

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

    last_date = dates[-1]
    last_value = float(values[-1])

    # Find observation nearest to 52 weeks before target_end_date
    target_52w_ago = target_end - pd.Timedelta(days=364)
    dists_target = np.abs((dates - target_52w_ago).days).values
    idx_target_anchor = int(np.argmin(dists_target))

    # Find observation nearest to 52 weeks before last observation's date
    last_52w_ago = last_date - pd.Timedelta(days=364)
    dists_last = np.abs((dates - last_52w_ago).days).values
    idx_last_anchor = int(np.argmin(dists_last))

    # If last_seasonal_counterpart is too far off, fall back to persistence
    if dists_last[idx_last_anchor] > 21:
        return max(0.0, last_value)

    target_anchor_value = float(values[idx_target_anchor])
    last_anchor_value = float(values[idx_last_anchor])

    # Guard against division by near-zero
    if last_anchor_value < 1.0:
        return max(0.0, last_value)

    raw_ratio = target_anchor_value / last_anchor_value

    # Dampen the ratio toward 1.0; stronger damping for extreme ratios
    if raw_ratio > 4.0 or raw_ratio < 0.25:
        damping = 0.3
    else:
        damping = 0.6

    damped_ratio = 1.0 + damping * (raw_ratio - 1.0)

    # If target anchor is also unreliable (far from ideal date), reduce correction
    if dists_target[idx_target_anchor] > 21:
        damped_ratio = 1.0 + 0.4 * (damped_ratio - 1.0)

    pred = last_value * damped_ratio
    return max(0.0, float(pred))


history = pd.read_csv("input/history.csv", parse_dates=["date"])
task = json.loads(Path("input/task.json").read_text())
prediction = float(forecast(history, task))
Path("working").mkdir(exist_ok=True)
Path("working/prediction.json").write_text(
    json.dumps({"prediction": prediction}, allow_nan=False)
)
```