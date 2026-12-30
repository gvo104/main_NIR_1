

```python
"""
Short-lag persistence for weekly Florida influenza hospital admissions.

Mechanism:
1. Read ./input/task.json for target_end_date; read ./input/history.csv, sort by date.
2. If history is empty, write 0.0 and exit.
3. Compute last_obs_date, last_obs, gap_days = (target_end_date - last_obs_date).days.
4. If gap_days <= 28: forecast = last_obs (pure persistence).
5. If gap_days > 28: forecast = mean of last min(8, n) observations.
6. Clamp forecast to max(0.0, forecast).
7. Write {"prediction": forecast} to ./working/prediction.json.

Rationale:
The parent used a 0.7/0.3 two-week blend for short-lag origins. The planner
direction n025-d000 hypothesizes that pure persistence (last value only) is
stronger when the target is only 14-28 days ahead, because the most recent
week's admission level is the best predictor of the next week's level in
flu hospitalization data. Ancestor n000 (pure persistence, MAE 407.74)
outperformed the parent (MAE 466.11), supporting this direction.

Deviation from parent: Replaced the 0.7*last + 0.3*second_last blend with
pure last-value persistence for the short-lag branch. Long-lag branch is
unchanged (trailing 8-week mean).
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
    last_obs_date = df.iloc[-1]["date"]
    last_obs = float(df.iloc[-1]["admissions"])
    gap_days = (target_end_date - last_obs_date).days

    if gap_days <= 28:
        # Short-lag: pure persistence
        forecast = last_obs
    else:
        # Long-lag: mean of last min(8, n) observations
        window = min(8, n)
        forecast = float(df["admissions"].iloc[-window:].mean())

    # Ensure nonnegative
    forecast = max(0.0, forecast)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```