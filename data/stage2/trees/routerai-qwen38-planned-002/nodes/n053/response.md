

```python
"""Gap-adaptive seasonal ratio with relaxed bounds for large gaps.
The parent's fixed [0.8,1.2] cap suppresses the seasonal signal when the
gap exceeds ~8 weeks. Here, alpha and bounds scale with gap_weeks:
small gaps use conservative parameters, large gaps allow the ratio to
move the forecast further (up to 5x or 0.2x). This lets the seasonal
adjustment actually reach the correct magnitude when the last observation
sits at a very different seasonal level from the target week."""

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

    # ref_target: all observations in the target ISO week (from prior years)
    mask_target = iso_weeks == target_week
    ref_target = x[mask_target.values]

    # ref_last: observations in the last obs's ISO week, excluding the last obs itself
    mask_last = iso_weeks == last_week
    ref_last = x[mask_last.values]
    if len(ref_last) > 0:
        ref_last = ref_last[:-1]

    if len(ref_last) >= 1 and len(ref_target) >= 1:
        seasonal_ref_last = float(np.median(ref_last))
        seasonal_ref_target = float(np.median(ref_target))

        if seasonal_ref_last > 0:
            ratio = seasonal_ref_target / seasonal_ref_last

            # Gap-dependent alpha and bounds
            if gap_weeks <= 4:
                alpha = 0.2
                lo, hi = 0.8, 1.2
            elif gap_weeks <= 12:
                alpha = 0.4
                lo, hi = 0.5, 2.0
            else:
                alpha = 0.7
                lo, hi = 0.2, 5.0

            ratio = max(lo, min(hi, ratio))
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