

```python
"""Gap-adaptive blend of persistence and seasonal reference for influenza forecasting.
For small publication gaps (≤2 weeks), uses pure persistence (last observation).
For large gaps, blends toward a seasonally-aware reference: the median of observations
from approximately the same calendar period one year before the target date. Falls back
to the 52-week median if no same-season observations exist. The blend weight decreases
linearly with gap size, clamped at 0.3 for gaps ≥20 weeks. This avoids the trend
extrapolation instability that hurt the parent (MAE 11744 vs persistence MAE 6332)."""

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
    last_obs = float(x[-1])

    # Robust typical level: median of last 52 observations
    recent_median = float(np.median(x[-min(52, n):]))

    # Seasonal reference: observations near the same calendar period last year
    target_last_year = target_end - pd.Timedelta(days=364)
    date_diffs = (dates - target_last_year).dt.days.abs()
    seasonal_mask = (date_diffs <= 21).values
    if int(np.sum(seasonal_mask)) >= 2:
        seasonal_ref = float(np.median(x[seasonal_mask]))
    else:
        seasonal_ref = recent_median

    # Gap-dependent blend weight on last observation
    if gap_weeks <= 2.0:
        w = 1.0
    elif gap_weeks >= 20.0:
        w = 0.3
    else:
        w = 1.0 - 0.7 * (gap_weeks - 2.0) / 18.0

    prediction = w * last_obs + (1.0 - w) * seasonal_ref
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