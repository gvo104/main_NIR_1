

```python
"""
Lag-adaptive hybrid: persistence for short-lag, annual analogue for long-lag.

Mechanism:
- Compute h = round((target_end_date - last_obs_date).days / 7), clamped to >= 1.
- If h <= 4: use the last observed admissions value (persistence).
- If h > 4: find the observation whose date is closest to (target_end_date - 364 days)
  and use its admissions value (annual analogue).
- Fallback: if no observation is within 28 days of the annual analogue date, use the
  median of all admissions. If history is empty, forecast = 0.
- Clip forecast to non-negative.

Rationale: SARIMA(s=52) is poorly identified on 83-138 rows. For short-lag origins,
the last observation is a strong predictor. For long-lag origins, the annual analogue
captures the seasonal position. This simple switch should dramatically reduce MAE
versus the parent.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json") as f:
        task = json.load(f)

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Fallback for empty history
    if len(history) == 0:
        forecast = 0.0
    else:
        last_obs_date = history["date"].iloc[-1]
        admissions = history["admissions"].values.astype(float)

        # Compute horizon in weeks
        h = round((target_end_date - last_obs_date).days / 7)
        h = max(h, 1)

        if h <= 4:
            # Persistence: use last observed value
            forecast = float(admissions[-1])
        else:
            # Annual analogue: find observation closest to target_end_date - 364 days
            target_analogue_date = target_end_date - pd.Timedelta(days=364)
            date_diffs = (history["date"] - target_analogue_date).abs()
            idx = date_diffs.idxmin()
            min_diff_days = date_diffs.iloc[idx].days

            if min_diff_days > 28:
                # Fallback to median if no close observation
                forecast = float(np.median(admissions))
            else:
                forecast = float(admissions[idx])

    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```