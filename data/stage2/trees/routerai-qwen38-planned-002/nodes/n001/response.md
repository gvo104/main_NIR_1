

```python
"""Seasonal naive forecast: use the observation nearest to 52 weeks before target_end_date, with exponential-weighted averaging of the 3 closest observations for robustness. This aligns the forecast to the correct seasonal position, avoiding the large errors from persistence when the last observation falls in a different season."""

import json
from pathlib import Path
import pandas as pd
import numpy as np


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    seasonal_ref = target_end - pd.Timedelta(days=364)

    dates = pd.DatetimeIndex(history["date"].values)
    values = history["admissions"].values.astype(float)

    if len(values) == 0:
        return 0.0

    day_diffs = np.abs((dates - seasonal_ref).days).values

    # Weighted average of the k closest observations to the seasonal reference
    k = min(3, len(values))
    top_k = np.argsort(day_diffs)[:k]

    # Exponential decay weighting: closer observations get more weight
    # Half-life of ~10 days (14-day scale parameter)
    weights = np.exp(-day_diffs[top_k] / 14.0)

    prediction = np.average(values[top_k], weights=weights)

    return max(0.0, float(prediction))


history = pd.read_csv("input/history.csv", parse_dates=["date"])
task = json.loads(Path("input/task.json").read_text())
prediction = float(forecast(history, task))
Path("working").mkdir(exist_ok=True)
Path("working/prediction.json").write_text(
    json.dumps({"prediction": prediction}, allow_nan=False)
)
```