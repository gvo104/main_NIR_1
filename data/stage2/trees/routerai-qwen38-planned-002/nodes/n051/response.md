

```python
"""Multi-year seasonal median reference with gap-adaptive blend for influenza forecasting.
Instead of using only last year's same-period observations, pools observations from all
available years that fall within 21 days of the target's calendar period (target_end - k*364
for k>=0). The median of this multi-year pool provides a lower-variance seasonal anchor,
particularly when the most recent year was atypical. The gap-adaptive blend weight is
unchanged from the parent (w=1.0 for gap<=2 weeks, linear decay to 0.3 at gap>=20 weeks)."""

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

    # Multi-year seasonal reference: pool observations within 21 days of
    # target_end - k*364 for any k >= 0 (up to 10 years back to be safe)
    seasonal_pool = []
    for k in range(0, 10):
        ref_date = target_end - pd.Timedelta(days=364 * k)
        date_diffs = (dates - ref_date).dt.days.abs()
        mask = (date_diffs <= 21).values
        seasonal_pool.extend(x[mask].tolist())

    if len(seasonal_pool) >= 2:
        seasonal_ref = float(np.median(seasonal_pool))
    else:
        seasonal_ref = float(np.median(x[-min(52, n):]))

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