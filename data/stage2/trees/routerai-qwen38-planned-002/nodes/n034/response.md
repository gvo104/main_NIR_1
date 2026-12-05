

```python
"""Weighted recent deseasonalized level with smoothed seasonal index.
Replaces the parent's log-linear trend extrapolation with an exponentially-
weighted median of the last 12 deseasonalized observations. This eliminates
extrapolation risk over large calendar gaps while adapting to recent level
shifts. The circular-kernel smoothed seasonal index (kernel [0.1,0.2,0.4,
0.2,0.1]) is retained for seasonal adjustment. The forecast is the weighted
median level multiplied by the target week's seasonal index, floored at zero."""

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

    iso_weeks = dates.isocalendar().week.values.astype(int)
    target_week = int(target_end.isocalendar().week)

    overall_median = np.median(values)
    if overall_median <= 0:
        return max(0.0, float(values[-1]))

    # Map week 53 to week 1 for 52-week circular indexing
    iso_weeks_mapped = np.where(iso_weeks == 53, 1, iso_weeks)
    target_week_mapped = 1 if target_week == 53 else target_week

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

    # Deseasonalize each observation
    smoothed_per_obs = np.array(
        [
            (
                smoothed[wk - 1]
                if not np.isnan(smoothed[wk - 1]) and smoothed[wk - 1] > 0
                else 1.0
            )
            for wk in iso_weeks_mapped
        ]
    )
    deseasonalized = values / smoothed_per_obs

    # Take last min(12, n) deseasonalized values
    n_recent = min(12, n)
    recent = deseasonalized[-n_recent:]

    if n < 4:
        level = float(recent[-1])
    else:
        # Exponential decay weights: most recent gets 1.0, each older gets 0.85x
        # i=0 is oldest in recent, i=n_recent-1 is most recent
        weights = 0.85 ** np.arange(n_recent - 1, -1, -1, dtype=float)
        # weights[0] = 0.85^(n_recent-1), weights[n_recent-1] = 0.85^0 = 1.0

        # Sort by weight ascending (oldest first), find weighted median
        order = np.argsort(weights)
        sorted_weights = weights[order]
        sorted_values = recent[order]
        cum_weights = np.cumsum(sorted_weights)
        total_weight = cum_weights[-1]
        threshold = 0.5 * total_weight
        idx = np.searchsorted(cum_weights, threshold)
        if idx >= n_recent:
            idx = n_recent - 1
        level = float(sorted_values[idx])

    # Seasonal index for target week
    idx_target = smoothed[target_week_mapped - 1]
    if np.isnan(idx_target) or idx_target <= 0:
        idx_target = 1.0

    prediction = max(0.0, level * idx_target)
    return float(prediction)


history = pd.read_csv("input/history.csv", parse_dates=["date"])
task = json.loads(Path("input/task.json").read_text())
prediction = float(forecast(history, task))
Path("working").mkdir(exist_ok=True)
Path("working/prediction.json").write_text(
    json.dumps({"prediction": prediction}, allow_nan=False)
)
```