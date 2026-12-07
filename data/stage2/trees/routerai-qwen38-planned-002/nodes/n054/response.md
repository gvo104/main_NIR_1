

```python
"""Recency-weighted seasonal forecast blended with persistence based on gap size.
For each target week, collect all prior-year observations at the same ISO week,
weight them by 0.55^(age_in_years), and compute a weighted mean as the seasonal
forecast. Blend with the last observed value (persistence) using gap-dependent
weights: 20% seasonal for gaps <= 3 weeks, 50% for 3-10 weeks, 75% for > 10 weeks.
This avoids anchoring to a stale last observation when the gap is large (up to 29 weeks),
while preserving strong persistence performance for small gaps. Deviation from planner:
always use weighted mean (not median) per the implementation note for robustness."""

import json
from pathlib import Path
import numpy as np
import pandas as pd


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    last_obs_date = history["date"].iloc[-1]
    gap_weeks = max(0.0, min(52.0, (target_end - last_obs_date).days / 7.0))

    x = history["admissions"].values.astype(float)
    last_obs = float(x[-1])

    target_week = target_end.isocalendar().week
    target_iso_year = int(target_end.isocalendar().year)

    # Vectorized ISO calendar extraction
    iso = history["date"].dt.isocalendar()
    iso_weeks = iso["week"].values
    iso_years = iso["year"].values.astype(int)

    # Find observations at the target ISO week
    mask = iso_weeks == target_week
    if np.any(mask):
        target_vals = x[mask]
        target_years = iso_years[mask]

        if len(target_vals) == 1:
            seasonal_forecast = float(target_vals[0])
        else:
            ages = np.maximum(0, target_iso_year - target_years).astype(float)
            weights = 0.55 ** ages
            seasonal_forecast = float(np.average(target_vals, weights=weights))
    else:
        seasonal_forecast = last_obs

    # Gap-dependent blend weight (fraction of seasonal in the final prediction)
    if gap_weeks <= 3:
        w_blend = 0.2
    elif gap_weeks <= 10:
        w_blend = 0.5
    else:
        w_blend = 0.75

    prediction = (1.0 - w_blend) * last_obs + w_blend * seasonal_forecast
    prediction = max(0.0, float(prediction))

    if not np.isfinite(prediction):
        prediction = 0.0

    return prediction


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