

```python
"""
Lag-aware persistence-analogue switch for NY influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv.
2. Compute gap_days = (target_end_date - last_observation_date).days.
3. If gap_days <= 21: use persistence (last observed admissions value).
4. Else: compute seasonal analogue (target_end_date - 364 days), find closest
   observation within 28 days; if found, use its value; otherwise use median
   of all admissions.
5. Clip to nonnegative.

Rationale: 28 of 35 origins have short lags (<=21 days) where the last
observation is the strongest signal. 7 origins have long gaps (161-203 days)
where a seasonal analogue is needed. Switching based on data freshness
reduces MAE versus a uniform ratio-scaled analogue approach that degrades
short-lag performance.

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
        # Seasonal analogue: find observation closest to (target_end_date - 364 days)
        analogue_date = target_end_date - pd.Timedelta(days=364)
        date_diffs = (history["date"] - analogue_date).abs()
        idx_A = date_diffs.idxmin()
        min_diff = date_diffs.min()

        if min_diff <= pd.Timedelta(days=28):
            forecast = float(history["admissions"].iloc[idx_A])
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