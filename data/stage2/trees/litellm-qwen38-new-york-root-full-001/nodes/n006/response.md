

```python
"""
Lag-adaptive forecast: persistence for short lags, seasonal naive for long lags.

Mechanism:
  1. Compute lag = (target_end_date - last_observation_date).days.
  2. If lag <= 21: use the last observed admissions value (persistence).
     Rationale: during an active flu season, admissions evolve gradually
     week-to-week, so the most recent observation is a strong predictor
     for the near-future target week.
  3. If lag > 21: use the prior-year same-week value (seasonal naive).
     Rationale: when the last observation is stale (more than 3 weeks
     before the target), it no longer reflects the target week's seasonal
     position, so the annual analogue is more informative.
  4. Fallback: if no observation is within 7 days of the analogue date
     (target_end_date - 364 days), use the median of all observations.

Applicability: Works for all 35 rolling origins. History spans at least
2 full flu seasons, ensuring prior-year data is always available for the
seasonal naive branch.

Deviations: None. Implements the planner direction exactly as specified.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])

    # Get the most recent observation date
    last_obs_date = history["date"].max()

    # Compute lag in days between last observation and target
    lag = (target_end_date - last_obs_date).days

    if lag <= 21:
        # Persistence branch: use the last observed admissions value
        prediction = float(history.loc[history["date"].idxmax(), "admissions"])
    else:
        # Seasonal naive branch: find the prior-year same-week value
        analogue_date = target_end_date - pd.Timedelta(days=364)
        history["diff"] = (history["date"] - analogue_date).abs()
        mask = history["diff"] <= pd.Timedelta(days=7)

        if mask.any():
            closest_idx = history["diff"][mask].idxmin()
            prediction = float(history.loc[closest_idx, "admissions"])
        else:
            # Fallback: median of all observations
            prediction = float(history["admissions"].median())

    # Clamp to nonnegative and ensure finite
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```