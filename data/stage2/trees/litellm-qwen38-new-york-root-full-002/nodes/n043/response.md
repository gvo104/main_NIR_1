

```python
"""
Multi-year seasonal average for long-lag NY influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv.
2. Compute gap_days = (target_end_date - last_observation_date).days.
3. If gap_days <= 21: use persistence (last observed admissions value).
4. Else (long-lag branch):
   a. Compute analogue_date = target_end_date - 364 days.
   b. Find all rows where |date - analogue_date| <= 21 days.
   c. If at least one is found: forecast = mean of their admissions values.
   d. If none within ±21 days: fall back to closest observation within ±28 days
      (parent behavior); if none within ±28 days, use median of all admissions.
5. Clip to nonnegative.

Deviation from parent: In the long-lag branch, instead of using a single
closest observation, we average all observations within ±21 days of the
seasonal analogue date. This provides a more robust seasonal estimate by
pooling multiple years' data around the same calendar position, reducing
year-specific noise for the 7 long-lag origins (161-203 day gaps).

No learned parameters; fully deterministic; runs in <1 second.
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

    # If history is empty, forecast = 0
    if len(history) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Compute gap in days between last observation and target end date
    last_date = history["date"].iloc[-1]
    gap_days = (target_end_date - last_date).days

    if gap_days <= 21:
        # Persistence: use last observed value as forecast
        forecast = float(history["admissions"].iloc[-1])
    else:
        # Seasonal analogue: find observations near (target_end_date - 364 days)
        analogue_date = target_end_date - pd.Timedelta(days=364)
        date_diffs = (history["date"] - analogue_date).abs()

        # Primary: mean of all observations within ±21 days
        mask_21 = date_diffs <= pd.Timedelta(days=21)
        if mask_21.any():
            forecast = float(history.loc[mask_21, "admissions"].mean())
        else:
            # Fallback: closest within ±28 days (parent behavior)
            mask_28 = date_diffs <= pd.Timedelta(days=28)
            if mask_28.any():
                idx_A = date_diffs.idxmin()
                forecast = float(history["admissions"].iloc[idx_A])
            else:
                # No close analogue available; fall back to median
                forecast = float(history["admissions"].median())

    # Clip to nonnegative
    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```