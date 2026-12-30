

```python
"""
Windowed annual analogue for long-lag, persistence for short-lag.

Mechanism:
- Compute lag_days = target_end_date.toordinal() - last_obs_date.toordinal()
- If lag_days <= 30: use persistence (last observation value) since recent momentum
  is the best signal when we're close to the target date.
- If lag_days > 30: use a windowed annual analogue:
  (a) Compute analogue_ord = target_ord - 365.
  (b) Find all observations within ±14 days of analogue_ord (using integer abs).
  (c) If at least one observation exists in the window, prediction = mean of those values.
  (d) If no observations in the window, fall back to the single nearest observation
      to analogue_ord.
  (e) If history is empty: prediction = 0.

Deviations from parent: Fixed the AttributeError on `.dt.toordinal()` (pandas' .dt
accessor does not expose toordinal). Replaced with `.apply(lambda x: x.toordinal())`
which calls the method on each Timestamp scalar individually. The numeric output is
identical to the parent's intended logic.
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
    target_ord = target_end_date.toordinal()

    # Load history
    df = pd.read_csv("./input/history.csv")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Convert dates to integer day-ordinals using apply on Timestamp scalars
    day_ord = df["date"].apply(lambda x: x.toordinal()).values.astype(np.int64)
    series = df["admissions"].values.astype(float)

    # Fallback: empty series
    if len(series) == 0:
        prediction = 0.0
    else:
        last_ord = int(day_ord[-1])
        lag_days = target_ord - last_ord

        if lag_days <= 30:
            # Short-lag: persistence (last observation captures recent momentum)
            prediction = float(series[-1])
        else:
            # Long-lag: windowed annual analogue
            analogue_ord = target_ord - 365

            # Find all observations within ±14 days of analogue_ord
            diff = np.abs(day_ord - analogue_ord)
            window_mask = diff <= 14

            if window_mask.sum() >= 1:
                # Mean of all observations in the window
                prediction = float(series[window_mask].mean())
            else:
                # Fallback: single nearest observation to analogue_ord
                idx = int(np.argmin(diff))
                prediction = float(series[idx])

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