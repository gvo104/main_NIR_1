

```python
"""Gap-adaptive blend of persistence and same-ISO-week seasonal median.
When the calendar gap between the last observation and target is small,
persistence dominates; when large, the median of prior-year same-ISO-week
values takes over. This corrects the parent's over-aggressive ratio-based
seasonal adjustment (MAE 18760) while preserving persistence's strength
(MAE 6333) in small-gap origins. No deviation from planner direction."""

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

    last_date = dates[-1]
    gap_days = (target_end - last_date).days
    persistence = float(values[-1])

    # Target ISO week number
    target_iso_week = target_end.isocalendar()[1]

    # Collect all observations falling in the same ISO week-of-year
    same_week_vals = []
    for d, v in zip(dates, values):
        if d.isocalendar()[1] == target_iso_week:
            same_week_vals.append(v)

    if len(same_week_vals) >= 1:
        seasonal_est = float(np.median(same_week_vals))
    else:
        seasonal_est = persistence

    # Gap-based blend weight: w=1 at gap=0 (pure persistence),
    # w≈0.05 at gap=84 (mostly seasonal)
    w = float(np.exp(-gap_days / 28.0))

    prediction = w * persistence + (1.0 - w) * seasonal_est
    prediction = max(0.0, prediction)

    if not np.isfinite(prediction):
        prediction = persistence

    return prediction


history = pd.read_csv("input/history.csv", parse_dates=["date"])
task = json.loads(Path("input/task.json").read_text())
prediction = float(forecast(history, task))
Path("working").mkdir(exist_ok=True)
Path("working/prediction.json").write_text(
    json.dumps({"prediction": prediction}, allow_nan=False)
)
```