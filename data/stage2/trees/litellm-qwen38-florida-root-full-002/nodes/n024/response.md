

```python
"""
Multi-week seasonal level for long-lag origins: weekly Florida influenza hospital admissions.

Mechanism:
1. Read ./input/task.json for target_end_date; read ./input/history.csv, parse dates, sort by date.
2. If history is empty, write {"prediction": 0.0} and exit.
3. Compute last_obs_date, last_obs, gap_days = (target_end_date - last_obs_date).days.
4. If gap_days <= 28: forecast = last_obs (persistence).
5. If gap_days > 28: take the last min(8, n) rows; forecast = mean of their admissions values.
6. Clamp forecast to max(0.0, forecast).
7. Write {"prediction": forecast} to ./working/prediction.json.

Rationale:
For long-lag origins (gap > 28 days), the parent's max(persistence, annual_analogue)
introduces upward bias when the November analogue is high (e.g., 652) relative to the
current spring season level (~330). The mean of the last 8 available weeks provides a
more stable estimate of the current season's intensity, reducing sensitivity to
single-week noise and avoiding the upward bias from max().

Deviation from the check example: The check illustrates the concept using 6 spring
weeks (mean=330.5), but the implementation takes the last min(8, n) rows as specified
in the implementation instructions. With the full 83-row history, the last 8 rows
include 2 additional weeks before 2024-03-23, yielding a slightly different mean.
The mechanism is identical; the check is an approximation.
"""

import json
import os
import pandas as pd


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback: if history is empty, write 0.0
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    n = len(df)

    # Compute gap: days between last observation and target_end_date
    last_obs_date = df.iloc[-1]["date"]
    last_obs = float(df.iloc[-1]["admissions"])
    gap_days = (target_end_date - last_obs_date).days

    if gap_days <= 28:
        # Short lag: use persistence (last observation)
        forecast = last_obs
    else:
        # Long lag: use mean of last min(8, n) rows
        window = min(8, n)
        recent = df.iloc[-window:]["admissions"]
        forecast = float(recent.mean())

    # Ensure nonnegative
    forecast = max(0.0, forecast)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```