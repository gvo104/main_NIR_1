

```python
"""
Single-point nearest analogue with 70% analogue weight for weekly Florida
influenza hospital admissions forecasting.

Mechanism:
- If the gap between the last observation date and target_end_date is <= 60 days,
  use the last observed admissions value (persistence).
- If gap > 60 days (long-lag):
  1. analogue_center = target_end_date - 364 days.
  2. Find the row in history with date closest to analogue_center.
  3. If that row's date is within 21 days of analogue_center, set
     analogue_value = its admissions. Otherwise, fall back to the median
     of all history admissions.
  4. prediction = 0.3 * last_value + 0.7 * analogue_value.
- Clamp prediction to >= 0.

Rationale: The 12-week window average (parent, MAE 411.05) dilutes the
peak-season signal by including off-peak weeks. A single nearest observation
to the analogue date captures the true seasonal level more accurately.
Additionally, for long-lag origins the last observed value comes from a
different seasonal phase (e.g., spring tail vs. winter peak) and carries
little predictive signal, so increasing the analogue weight from 50% to 70%
reduces the downward bias from the irrelevant last value.

No material deviation from the planner direction.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback: if history is empty, write 0.0
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Fallback: if history has only 1 row, use that value
    if len(df) < 2:
        prediction = max(0.0, float(df.iloc[0]["admissions"]))
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Get last observation
    last_date = df.iloc[-1]["date"]
    last_value = float(df.iloc[-1]["admissions"])

    # Compute gap in calendar days
    gap = (target_end_date - last_date).days

    if gap <= 60:
        # Short lag: use the most recent observed value (persistence)
        prediction = last_value
    else:
        # Long lag: single-point nearest analogue with 70% weight
        analogue_center = target_end_date - pd.Timedelta(days=364)

        # Find the row with date closest to analogue_center
        date_diffs = (df["date"] - analogue_center).abs()
        idx = date_diffs.idxmin()
        min_diff_days = date_diffs[idx].days

        if min_diff_days <= 21:
            # Nearest observation is within 21 days of analogue center
            analogue_value = float(df.iloc[idx]["admissions"])
        else:
            # Fallback: median of all history admissions
            analogue_value = float(np.median(df["admissions"].values))

        prediction = 0.3 * last_value + 0.7 * analogue_value

    # Ensure finite and nonnegative
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```