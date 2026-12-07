

```python
"""Circular-kernel smoothed seasonal indices for multiplicative adjustment.
Reduces variance in per-week seasonal ratio estimates by pooling information
from adjacent ISO weeks via a 5-point circular kernel [0.1,0.2,0.4,0.2,0.1].
With only 1-3 observations per ISO week, raw medians are high-variance; the
smoothed ratio of target-week index to last-week index provides a more stable
seasonal correction than the parent's unsmoothed approach."""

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

    iso_weeks = dates.isocalendar().week.values.astype(int)
    target_week = int(target_end.isocalendar().week)

    overall_median = np.median(values)
    if overall_median <= 0:
        return max(0.0, float(values[-1]))

    # Map week 53 to week 1 for 52-week circular indexing
    iso_weeks_mapped = np.where(iso_weeks == 53, 1, iso_weeks)
    target_week_mapped = 1 if target_week == 53 else target_week
    last_week = int(iso_weeks[-1])
    last_week_mapped = 1 if last_week == 53 else last_week

    # Compute raw seasonal index for each ISO week (1-52)
    raw_idx = np.full(52, np.nan)
    for wk in range(1, 53):
        mask = iso_weeks_mapped == wk
        if mask.sum() > 0:
            raw_idx[wk - 1] = float(np.median(values[mask]) / overall_median)

    # Circular kernel smoothing with renormalization over available neighbors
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

    # Retrieve smoothed indices for target and last-observed weeks
    idx_target = smoothed[target_week_mapped - 1]
    idx_last = smoothed[last_week_mapped - 1]

    if np.isnan(idx_target):
        idx_target = 1.0
    if np.isnan(idx_last) or idx_last <= 0:
        idx_last = 1.0

    # Multiplicative adjustment, clamped to [0.3, 3.0]
    adjustment = idx_target / idx_last
    adjustment = float(np.clip(adjustment, 0.3, 3.0))

    prediction = float(values[-1]) * adjustment
    return max(0.0, float(prediction))


history = pd.read_csv("input/history.csv", parse_dates=["date"])
task = json.loads(Path("input/task.json").read_text())
prediction = float(forecast(history, task))
Path("working").mkdir(exist_ok=True)
Path("working/prediction.json").write_text(
    json.dumps({"prediction": prediction}, allow_nan=False)
)
```