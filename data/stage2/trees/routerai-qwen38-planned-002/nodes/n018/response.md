

```python
"""Median-based seasonal indices with recency-weighted level for influenza
hospital admission forecasting. Computes per-ISO-week medians of
observation-to-cumulative-level ratios, then applies the target week's index
to a recency-weighted level estimate. Avoids the 52-parameter estimation
problem of ETS on short or gappy histories. Deviation from parent: replaces
the failed ETS import with the planner's seasonal-index method, which is
robust to outliers and requires no state-space convergence."""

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

    if n < 10:
        return max(0.0, float(values[-1]))

    # Extract ISO week-of-year for each observation
    iso_weeks = np.array([d.isocalendar()[1] for d in dates])

    # Compute recency-weighted level for the full series
    # w_i = decay^(n-1-i): most recent gets weight 1, older get less
    decay = 0.98
    weights = decay ** np.arange(n - 1, -1, -1)
    level = float(np.sum(weights * values) / np.sum(weights))

    # Compute cumulative levels recursively:
    # level_i = sum_{j=0}^{i} decay^(i-j) * x_j / sum_{j=0}^{i} decay^(i-j)
    levels = np.zeros(n)
    cum_wsum = 0.0
    cum_w = 0.0
    for i in range(n):
        cum_wsum = decay * cum_wsum + values[i]
        cum_w = decay * cum_w + 1.0
        levels[i] = cum_wsum / cum_w

    # Compute ratio x_i / level_i for each observation
    ratios = np.ones(n)
    mask_pos = levels > 0
    ratios[mask_pos] = values[mask_pos] / levels[mask_pos]

    # For each ISO week, compute median of ratios (require >= 2 obs)
    unique_weeks = np.unique(iso_weeks)
    week_indices = {}
    for w in unique_weeks:
        wm = iso_weeks == w
        wr = ratios[wm]
        if len(wr) >= 2:
            week_indices[int(w)] = float(np.median(wr))
        else:
            week_indices[int(w)] = 1.0

    # Target and last-observed ISO weeks
    target_week = int(target_end.isocalendar()[1])
    last_week = int(iso_weeks[-1])

    target_index = week_indices.get(target_week, 1.0)
    last_index = week_indices.get(last_week, 1.0)

    # Seasonal adjustment ratio
    if last_index > 0:
        ratio = target_index / last_index
    else:
        ratio = 1.0

    prediction = level * ratio
    prediction = max(0.0, float(prediction))

    # Ensure finite
    if not np.isfinite(prediction):
        prediction = max(0.0, float(values[-1]))

    return prediction


history = pd.read_csv("input/history.csv", parse_dates=["date"])
task = json.loads(Path("input/task.json").read_text())
prediction = float(forecast(history, task))
Path("working").mkdir(exist_ok=True)
Path("working/prediction.json").write_text(
    json.dumps({"prediction": prediction}, allow_nan=False)
)
```