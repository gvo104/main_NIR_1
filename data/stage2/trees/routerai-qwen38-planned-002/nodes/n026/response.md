

```python
"""Persistence with conservative capped multiplicative seasonal ratio.
Base forecast is the last observed value (persistence, MAE 6332). A small
multiplicative adjustment (alpha 0.1-0.2) is applied using the ratio of
median prior-year values in the target ISO week to median prior-year values
in the last observation's ISO week. The ratio is clamped to [0.8, 1.2],
limiting the maximum adjustment to ~4% of the base. This extracts a fraction
of the seasonal signal (full ratio gave MAE 9182) while staying anchored to
the strong persistence baseline, avoiding the overfitting of the EW trend
model (MAE 11744)."""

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

    # ISO week numbers for all observations
    iso_weeks = history["date"].apply(lambda d: d.isocalendar().week)
    target_week = target_end.isocalendar().week
    last_week = last_obs_date.isocalendar().week

    # ref_target: all observations in the target ISO week
    mask_target = (iso_weeks == target_week)
    ref_target = x[mask_target.values]

    # ref_last: observations in the last obs's ISO week, excluding the last obs itself
    mask_last = (iso_weeks == last_week)
    ref_last = x[mask_last.values]
    if len(ref_last) > 0:
        ref_last = ref_last[:-1]

    if len(ref_last) >= 1 and len(ref_target) >= 1:
        seasonal_ref_last = float(np.median(ref_last))
        seasonal_ref_target = float(np.median(ref_target))

        if seasonal_ref_last > 0:
            ratio = seasonal_ref_target / seasonal_ref_last
            ratio = max(0.8, min(1.2, ratio))
            alpha = 0.2 if gap_weeks <= 8 else 0.1
            prediction = last_obs * (1.0 + alpha * (ratio - 1.0))
        else:
            prediction = last_obs
    else:
        prediction = last_obs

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