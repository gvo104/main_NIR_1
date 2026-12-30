

```python
"""
Lag-aware routing: persistence for short-lag, annual analogue for long-lag.

Mechanism:
- Compute lag_days = (target_end_date - last_obs_date).days
- If lag_days <= 30: use persistence (last observation value) since recent momentum
  is the best signal when we're close to the target date.
- If lag_days > 30: use the annual analogue (observation closest to target_end_date - 365 days)
  since no model can reliably extrapolate 23-29 weeks of flu dynamics, but the annual
  pattern provides the most reliable signal.

Rationale: The 28 short-lag (14-day) origins dominate the MAE. For these, the last
observation captures recent momentum better than a poorly-estimated 52-week seasonal
curve (only 1.6-2.6 years of data). For the 7 long-lag origins (161-203 days), the
annual analogue is the most reliable signal since the last observation is too stale.

Deviations from plan: None.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Load task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.to_datetime(task["target_end_date"])

    # Load history
    df = pd.read_csv("./input/history.csv")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    series = df.set_index("date")["admissions"].astype(float)

    # Fallback: empty series
    if len(series) == 0:
        prediction = 0.0
    else:
        last_obs_date = series.index[-1]
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 30:
            # Short-lag: persistence (last observation captures recent momentum)
            prediction = float(series.iloc[-1])
        else:
            # Long-lag: annual analogue (closest observation to target - 365 days)
            analogue_target = target_end_date - pd.Timedelta(days=365)
            idx = series.index.get_indexer([analogue_target], method="nearest")[0]
            if idx >= 0:
                prediction = float(series.iloc[idx])
            else:
                prediction = 0.0

    # Ensure nonnegative and finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```