

```python
#!/usr/bin/env python3
"""
Short-lag last-observation persistence for weekly California influenza
hospital admissions.

Mechanism:
- Read history.csv and task.json; parse target_end_date; sort history by date.
- If history is empty, write 0.0.
- Let last_date and last be the final row.
- Compute gap_days = (target_end_date - last_date).days.
- If gap_days <= 28: prediction = last (pure persistence).
- If gap_days > 28: analogue = target_end_date - 364 days; prediction = mean
  of admissions for rows within ±28 days of analogue; if no such rows and
  at least 4 rows exist, use median of last 4; if fewer rows, use last.
- If no rows, use 0.0.
- Clip to nonnegative; if nonfinite, use last if finite else 0.0.

Deviation from parent (n037): The parent used a 50/50 blend of last observation
and a prior-year seasonal ratio for short-lag cases. This version removes that
blend and uses pure last-observation persistence for short-lag, based on the
finding that n017 (pure persistence + same long-lag logic) had MAE 522.375
while n037 (with the ratio blend) had MAE 543.955.

Control check trace:
- target_end_date = 2024-11-23, last_date = 2024-11-09, gap = 14 <= 28
- Short branch taken: prediction = 142 (the last observation)
- Ignores 2023-11-25 (459) and 2023-11-11 (231) as expected.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    last_row = df.iloc[-1]
    last_date = last_row["date"]
    last_admissions = float(last_row["admissions"])

    gap_days = (target_end_date - last_date).days

    if gap_days <= 28:
        # Short-lag: pure persistence
        forecast = last_admissions
    else:
        # Long-lag: annual analogue with ±28-day window
        analogue_date = target_end_date - pd.Timedelta(days=364)
        date_diffs = (df["date"] - analogue_date).abs()
        mask = date_diffs <= pd.Timedelta(days=28)
        selected = df.loc[mask, "admissions"]

        if len(selected) >= 1:
            forecast = float(selected.mean())
        else:
            n = len(df)
            if n >= 4:
                forecast = float(df["admissions"].iloc[-4:].median())
            else:
                forecast = last_admissions

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = last_admissions if np.isfinite(last_admissions) else 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```