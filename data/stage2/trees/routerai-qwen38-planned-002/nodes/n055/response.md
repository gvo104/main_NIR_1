

```python
"""Weighted multi-point seasonal anchor with gap blend for influenza forecasting.
Uses exponentially-weighted average of top-3 nearest observations to the 52-week
anchor date to smooth single-week noise. Blends with persistence using a gap-dependent
weight. Removes the counterproductive ratio scaling and trend adjustment from the parent.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    history = history.sort_values("date").reset_index(drop=True)

    last_obs_date = history["date"].iloc[-1]
    last_obs_val = float(history["admissions"].iloc[-1])
    gap_days = (target_end - last_obs_date).days

    # Seasonal anchor: 52 weeks before target
    anchor_date = target_end - pd.Timedelta(weeks=52)

    # Find 3 closest observations to anchor_date
    diffs = (history["date"] - anchor_date).abs()
    top3_idx = diffs.nsmallest(3).index

    # Exponential weights based on distance in days
    dists = np.array([float(diffs.loc[i].days) for i in top3_idx])
    vals = np.array([float(history["admissions"].iloc[i]) for i in top3_idx])

    weights = np.exp(-dists / 14.0)
    weights /= weights.sum()

    seasonal_forecast = float(np.dot(weights, vals))

    # Gap-dependent blend: small gap -> persistence, large gap -> seasonal
    w = min(1.0, gap_days / 21.0)
    forecast_val = (1.0 - w) * last_obs_val + w * seasonal_forecast

    forecast_val = max(0.0, forecast_val)
    return forecast_val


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