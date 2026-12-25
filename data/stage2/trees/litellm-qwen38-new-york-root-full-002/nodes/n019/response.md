

```python
"""
Weighted multi-point annual analogue for long-lag forecasting of weekly NY influenza
hospital admissions.

Mechanism:
- Compute h = max(1, round((target_end_date - last_obs_date).days / 7)).
- If h <= 4 (short-lag): use persistence (forecast = last observed admissions).
- If h > 4 (long-lag):
    a) Compute analogue_date = target_end_date - 364 days.
    b) Find all observations with |date_i - analogue_date| <= 21 days.
    c) If at least one found: compute distance-weighted average where
       weight_i = 1 / (1 + |date_i - analogue_date|.days).
       forecast = sum(w_i * val_i) / sum(w_i).
    d) Fallback: if no observations within 21 days, use median of all admissions.
- If history is empty, forecast = 0.
- Clip forecast to max(0, forecast).

Rationale: For long-lag origins, the single closest observation to the annual
analogue date can be noisy. By averaging over a window of nearby weeks with
inverse-distance weighting, we reduce variance while preserving the seasonal
signal. The weight decays as 1/(1+d) so the closest point dominates but
neighbors provide smoothing.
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
            # Annual analogue with weighted multi-point
            analogue_date = target_end_date - pd.Timedelta(days=364)

            # Compute absolute day differences for all observations
            date_diffs = (history["date"] - analogue_date).abs()
            diff_days = date_diffs.dt.days  # integer days

            # Find observations within 21 days of the analogue date
            mask = diff_days <= 21

            if mask.any():
                # Distance-weighted average: weight_i = 1 / (1 + |diff_days_i|)
                weights = 1.0 / (1.0 + diff_days[mask].astype(float))
                values = admissions[mask]
                forecast = float(np.sum(weights * values) / np.sum(weights))
            else:
                # Fallback: median of all admissions
                forecast = float(np.median(admissions))

    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```