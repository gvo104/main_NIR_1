

```python
"""
Windowed seasonal analogue for long-lag NY influenza hospital admissions forecasting.

Mechanism:
1. Read ./input/task.json and ./input/history.csv.
2. Parse dates; sort history by date.
3. If history is empty, write prediction 0.0 and return.
4. Compute gap_days = (target_end_date - last_observation_date).days.
5. If gap_days <= 21: forecast = mean of last min(4, n) admissions values
   (smoothed persistence for short-lag origins).
6. Else (long-lag): compute analogue_date = target_end_date - 364 days.
   Create a mask for history rows where abs(date - analogue_date) <= 14 days.
   If the mask selects at least one row, forecast = mean of admissions for those rows.
   Else, find the single closest observation to analogue_date and use its value.
   If no observations exist at all, forecast = median of all admissions.
7. Clip forecast to max(0, forecast).
8. Write {"prediction": forecast} to ./working/prediction.json.

Rationale: For the 7 long-lag origins (161-203 day gap), averaging all observations
within +/-14 days of the seasonal analogue date provides a more robust estimate of
the seasonal level than a single observation, reducing the impact of week-to-week
noise at that calendar position while preserving the seasonal signal.

Deviation from parent: The parent uses the single closest observation to the
analogue date for long-lag origins. This implementation averages all observations
within a 14-day window around the analogue date, which smooths over weekly noise.

Deterministic, no learned parameters, runs in <1 second.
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
        # Smoothed persistence: mean of last min(4, n) values
        n = len(history)
        k = min(4, n)
        forecast = float(history["admissions"].iloc[-k:].mean())
    else:
        # Long-lag: windowed seasonal analogue
        analogue_date = target_end_date - pd.Timedelta(days=364)
        date_diffs = (history["date"] - analogue_date).abs()

        # Mask for observations within +/-14 days of analogue date
        window_mask = date_diffs <= pd.Timedelta(days=14)

        if window_mask.sum() >= 1:
            forecast = float(history.loc[window_mask, "admissions"].mean())
        else:
            # No observations in the window; fall back to single closest observation
            idx_A = date_diffs.idxmin()
            forecast = float(history["admissions"].iloc[idx_A])

    # Clip to nonnegative
    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```