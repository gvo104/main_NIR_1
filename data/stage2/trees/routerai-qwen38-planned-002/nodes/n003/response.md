

```python
"""Seasonally-adjusted persistence via multiplicative weekly indices.
Adjusts the last observation by the ratio of seasonal indices at the target
week versus the last-observed week. When the gap is small the ratio is near 1
(reducing to persistence); when the gap spans different flu seasons it corrects
for the seasonal level difference. Uses median-based seasonal indices per ISO
week number, clamped to [0.2, 5.0] to avoid extreme ratios from sparse groups."""

import json
from pathlib import Path
import pandas as pd
import numpy as np


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])

    dates = pd.DatetimeIndex(history["date"].values)
    values = history["admissions"].values.astype(float)

    if len(values) == 0:
        return 0.0

    # ISO week numbers for each observation and for target
    iso_weeks = dates.isocalendar().week.values.astype(int)
    target_week = int(target_end.isocalendar().week)

    # Overall median as baseline for seasonal indices
    overall_median = np.median(values)
    if overall_median <= 0:
        return max(0.0, float(values[-1]))

    # Build seasonal index dictionary: median per ISO week / overall median
    seasonal_idx = {}
    for wk in range(1, 54):
        mask = (iso_weeks == wk)
        if mask.sum() > 0:
            seasonal_idx[wk] = float(np.median(values[mask]) / overall_median)

    # Last observation and its ISO week
    last_val = float(values[-1])
    last_week = int(iso_weeks[-1])

    # Retrieve seasonal indices (default 1.0 if week not observed)
    idx_target = seasonal_idx.get(target_week, 1.0)
    idx_last = seasonal_idx.get(last_week, 1.0)

    # Guard against zero division
    if idx_last <= 0:
        idx_last = 1.0

    # Multiplicative adjustment, clamped to avoid extremes
    adjustment = idx_target / idx_last
    adjustment = float(np.clip(adjustment, 0.2, 5.0))

    prediction = last_val * adjustment
    return max(0.0, float(prediction))


history = pd.read_csv("input/history.csv", parse_dates=["date"])
task = json.loads(Path("input/task.json").read_text())
prediction = float(forecast(history, task))
Path("working").mkdir(exist_ok=True)
Path("working/prediction.json").write_text(
    json.dumps({"prediction": prediction}, allow_nan=False)
)
```