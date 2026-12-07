

```python
"""Robust 4-week median level with faster gap decay for influenza forecasting.

Replaces the parent's single last-observation persistence with a 4-week median
(robust to single-week noise) and uses a faster gap decay (reaching 50% seasonal
weight by week 8 instead of week 11) to more quickly acknowledge that stale
observations are in a different epidemiological context. Seasonal reference uses
a wider 35-day window around the same calendar period one year prior."""

import json
from pathlib import Path
import numpy as np
import pandas as pd


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    last_obs_date = history["date"].iloc[-1]
    gap_weeks = max(0.0, min(52.0, (target_end - last_obs_date).days / 7.0))

    x = history["admissions"].values.astype(float)
    n = len(x)
    dates = history["date"]

    # Robust level: median of last min(4, n) admissions
    robust_level = float(np.median(x[-min(4, n):]))

    # Seasonal reference: observations within 35 days of (target_end - 364 days)
    target_last_year = target_end - pd.Timedelta(days=364)
    date_diffs = (dates - target_last_year).dt.days.abs()
    seasonal_mask = (date_diffs <= 35).values
    if int(np.sum(seasonal_mask)) >= 2:
        seasonal_ref = float(np.median(x[seasonal_mask]))
    else:
        seasonal_ref = float(np.median(x[-min(52, n):]))

    # Faster gap-dependent blend weight: reaches 0.3 by week 14
    if gap_weeks <= 2.0:
        w = 1.0
    elif gap_weeks >= 14.0:
        w = 0.3
    else:
        w = 1.0 - 0.7 * (gap_weeks - 2.0) / 12.0

    prediction = w * robust_level + (1.0 - w) * seasonal_ref
    return max(0.0, float(prediction))


def main():
    history = pd.read_csv("input/history.csv", parse_dates=["date"])
    task = json.loads(Path("input/task.json").read_text())
    prediction = float(forecast(history, task))

    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    Path("working").mkdir(exist_ok=True)
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": prediction}, allow_nan=False)
    )


if __name__ == "__main__":
    main()
```