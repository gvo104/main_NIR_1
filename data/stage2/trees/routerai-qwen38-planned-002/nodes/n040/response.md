

```python
"""Clipped YoY seasonal ratio with adaptive gap-based blending.

Implements n019-d001: when observations exist near both 52 and 104 weeks
before the target, the ratio captures year-over-year intensity trend.
The ratio (clipped to [0.5, 2.0]) applied to the 52-week-ago value
extrapolates trend one more year. The blend weight on the seasonal
component increases with the gap between last observation and target,
since recent values become less relevant when far from the target date.
Falls back to persistence/median when seasonal data is insufficient.
Deviation from parent: replaces fixed 85/15 blend with adaptive weights
(70-95% seasonal) and adds trend extrapolation via clipped ratio.
"""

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
    if n == 1:
        return max(0.0, float(values[0]))

    # Ensure sorted by date
    order = np.argsort(dates)
    dates = dates[order]
    values = values[order]

    gap = int((target_end - dates[-1]).days)

    # Very recent: persistence
    if gap <= 7:
        return max(0.0, float(values[-1]))
    if gap <= 14:
        if n >= 2:
            return max(0.0, 0.7 * float(values[-1]) + 0.3 * float(values[-2]))
        return max(0.0, float(values[-1]))

    # Find 52-week-ago observation
    target_52 = target_end - pd.Timedelta(days=364)
    diffs_52 = np.abs((dates - target_52).days).values
    idx_52 = int(np.argmin(diffs_52))
    d52 = int(diffs_52[idx_52])

    if d52 > 14:
        # No good seasonal reference, fall back to recent median
        return max(0.0, float(np.median(values[-min(4, n):])))

    seasonal = float(values[idx_52])

    if seasonal <= 0:
        return max(0.0, float(np.median(values[-min(4, n):])))

    # Find 104-week-ago for trend ratio
    target_104 = target_end - pd.Timedelta(days=728)
    diffs_104 = np.abs((dates - target_104).days).values
    idx_104 = int(np.argmin(diffs_104))
    d104 = int(diffs_104[idx_104])

    if d104 <= 14 and values[idx_104] >= 50:
        ratio = seasonal / float(values[idx_104])
        ratio = float(np.clip(ratio, 0.5, 2.0))
        seasonal_adjusted = seasonal * ratio
    else:
        seasonal_adjusted = seasonal

    # Adaptive blend: more seasonal weight when gap is larger
    if gap <= 30:
        w_seasonal = 0.70
    elif gap <= 60:
        w_seasonal = 0.80
    elif gap <= 120:
        w_seasonal = 0.90
    else:
        w_seasonal = 0.95

    recent = float(np.median(values[-min(4, n):]))
    prediction = w_seasonal * seasonal_adjusted + (1.0 - w_seasonal) * recent

    # Clip to valid range
    max_val = float(np.max(values))
    prediction = max(0.0, min(prediction, max_val * 2.0))

    if not np.isfinite(prediction):
        return 0.0

    return prediction


history = pd.read_csv("input/history.csv", parse_dates=["date"])
task = json.loads(Path("input/task.json").read_text())
prediction = float(forecast(history, task))
Path("working").mkdir(exist_ok=True)
Path("working/prediction.json").write_text(
    json.dumps({"prediction": prediction}, allow_nan=False)
)
```