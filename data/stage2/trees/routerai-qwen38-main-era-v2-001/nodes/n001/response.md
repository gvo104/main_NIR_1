```python
"""Seasonal-analog forecast for weekly US influenza hospital admissions.

Improvement over the parent (naive last-value):
When the last observation is more than 2 weeks before the target, the naive
approach ignores seasonal position and performs poorly. This program uses the
average of observations near 52 weeks before target_end_date as the forecast,
capturing the seasonal pattern. For short gaps (<= 2 weeks), exponential
smoothing on recent values is used instead.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path


def main():
    history = pd.read_csv("input/history.csv", parse_dates=["date"])
    task = json.loads(Path("input/task.json").read_text())
    target_end_date = pd.Timestamp(task["target_end_date"])

    history = history.sort_values("date").reset_index(drop=True)
    dates = pd.DatetimeIndex(history["date"])
    values = history["admissions"].values.astype(float)
    n = len(values)

    last_date = dates[-1]
    gap_days = int((target_end_date - last_date).days)
    gap_weeks = gap_days / 7.0

    if gap_weeks <= 2.0:
        # Short gap: exponential smoothing on recent observations
        alpha = 0.4
        level = values[-1]
        for i in range(n - 1, max(n - 8, -1), -1):
            level = alpha * values[i] + (1 - alpha) * level
        prediction = level
    else:
        # Large gap: use seasonal analog (average near 52 weeks before target)
        target_52w = target_end_date - pd.Timedelta(weeks=52)
        window = pd.Timedelta(days=14)
        mask = (dates >= target_52w - window) & (dates <= target_52w + window)
        if mask.sum() >= 1:
            prediction = values[mask].mean()
        else:
            prediction = values[-1]

    prediction = max(0.0, float(prediction))

    Path("working").mkdir(exist_ok=True)
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": round(prediction, 2)}) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
```