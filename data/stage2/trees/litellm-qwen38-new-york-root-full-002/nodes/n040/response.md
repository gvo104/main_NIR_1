

```python
"""
Single-point annual analogue revert for long-lag forecasting of weekly NY influenza
hospital admissions.

Mechanism:
- Compute h = max(1, round((target_end_date - last_obs_date).days / 7)).
- If h <= 4 (short-lag): use persistence (forecast = last observed admissions).
- If h > 4 (long-lag):
    a) Compute analogue_date = target_end_date - 364 days.
    b) Find the single row in history with minimum |date_i - analogue_date|.
    c) Set forecast to that row's admissions value.
- Fallback: if history is empty, forecast = 0.
- Clip: forecast = max(0, forecast).

Rationale: The parent (n019) used an inverse-distance weighted average over a
±21-day window around the annual analogue date. The hypothesis is that averaging
over neighboring weeks biases the forecast toward a different phase of the
seasonal curve. The single closest observation to the analogue date is a less
biased point estimate. This direction reverts to the single-point approach used
by n008, which scored 349.74 MAE vs. the parent's 350.97 on the same 35 origins.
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
            # Single-point annual analogue
            analogue_date = target_end_date - pd.Timedelta(days=364)

            # Compute absolute day differences for all observations
            date_diffs = (history["date"] - analogue_date).abs()
            diff_days = date_diffs.dt.days

            # Find the single closest observation to the analogue date
            idx = diff_days.idxmin()
            forecast = float(admissions[idx])

    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```