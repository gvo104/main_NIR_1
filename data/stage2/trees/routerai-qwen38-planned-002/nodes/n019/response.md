

```python
"""Robust median level with fixed small seasonal blend.

Uses the median of the last 4 observations as a robust base level,
blending in a fixed 15% weight on the 52-week-ago observation (when
within 7 days of ideal). This eliminates sensitivity to single-observation
spikes that plague EWM-based approaches and avoids extreme multiplicative
ratio values that caused the parent's catastrophic MAE of 23737.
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

    # Base level: median of last min(4, n) observations
    window = min(4, n)
    base_level = float(np.median(values[-window:]))

    if base_level <= 0:
        return 0.0

    # Find observation closest to target_end - 364 days (ideal seasonal date)
    target_52 = target_end - pd.Timedelta(days=364)
    diffs_52 = np.abs((dates - target_52).days).values
    idx_52 = int(np.argmin(diffs_52))
    day_diff = int(diffs_52[idx_52])

    if day_diff <= 7:
        seasonal_value = float(values[idx_52])
        prediction = 0.85 * base_level + 0.15 * seasonal_value
    else:
        prediction = base_level

    # Clip to nonnegative and finite
    prediction = max(0.0, float(prediction))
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