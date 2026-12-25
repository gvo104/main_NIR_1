

```python
"""
Last-observation persistence for short-lag NY influenza hospital admissions.

Mechanism:
1. Read ./input/task.json and ./input/history.csv.
2. Parse dates; sort history by date.
3. If history is empty, write prediction 0.0 and return.
4. Compute gap_days = (target_end_date - last_observation_date).days.
5. If gap_days <= 21: forecast = float(last observation's admissions value).
   Rationale: During season transitions, influenza admissions change rapidly.
   The last value captures the current trajectory, while averaging dilutes it
   with older values from a different phase of the epidemic curve.
6. Else: compute analogue_date = target_end_date - 364 days. Find the history
   observation whose date is closest to analogue_date. If the minimum absolute
   date difference is <= 28 days, forecast = that observation's value.
   Otherwise, forecast = median of all admissions.
7. Clip forecast to max(0, forecast).
8. Write {"prediction": forecast} to ./working/prediction.json.

Deviation from parent: The parent used mean of last 4 for short-lag origins.
This version uses only the single last observation, which better captures
rapid trajectory changes during epidemic onset/offset phases.

Fully deterministic, no learned parameters, runs in <1 second.
"""

import json
import os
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
        # Last-observation persistence: use the single most recent value
        forecast = float(history["admissions"].iloc[-1])
    else:
        # Seasonal analogue: find observation closest to (target_end_date - 364 days)
        analogue_date = target_end_date - pd.Timedelta(days=364)
        date_diffs = (history["date"] - analogue_date).abs()
        idx_min = date_diffs.idxmin()
        min_diff = date_diffs.min()

        if min_diff <= pd.Timedelta(days=28):
            forecast = float(history["admissions"].iloc[idx_min])
        else:
            # No close analogue available; fall back to median of all admissions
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