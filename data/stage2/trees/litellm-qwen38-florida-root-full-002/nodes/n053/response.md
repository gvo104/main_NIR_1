

```python
"""
Long-lag latest-level persistence for weekly Florida influenza hospital admissions.

Mechanism:
1. Read task.json for target_end_date; read history.csv, sort by date.
2. If history empty, write 0.0 and exit.
3. Compute last_obs_date, last_obs, gap_days = (target_end_date - last_obs_date).days.
4. If gap_days <= 28 and n >= 2: forecast = 0.7 * last_obs + 0.3 * second_last_obs.
5. If gap_days <= 28 and n == 1: forecast = last_obs.
6. If gap_days > 28: forecast = last_obs (latest observation persistence).
7. Clamp forecast to max(0.0, forecast).
8. Write {"prediction": forecast} to ./working/prediction.json.

Rationale:
For short-lag origins, the most recent observation carries a strong persistence signal,
blended with the prior week for a conservative hedge. For long-lag origins (gap > 28 days),
the latest observation is used directly rather than a trailing 8-week mean. The hypothesis
is that when the target is far ahead, an 8-week trailing mean mixes older weeks and can
dilute the most current level. Using the latest observation as the long-lag persistence
estimate should reduce MAE on the long-lag origins when the recent level is closer than
the smoothed mean. This is supported by the ancestor n000 (pure persistence, MAE 407.74)
outperforming the parent's 8-week long-lag mean (MAE 466.11).

Deviation from parent: The parent used mean of last min(8, n) observations for long-lag
origins. This implementation replaces that with the single latest observation, following
the selected planner direction n025-d001.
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
        if n >= 2:
            second_last_obs = float(df.iloc[-2]["admissions"])
            forecast = 0.7 * last_obs + 0.3 * second_last_obs
        else:
            forecast = last_obs
    else:
        # Long lag: use the latest observation directly
        forecast = last_obs

    # Ensure nonnegative
    forecast = max(0.0, forecast)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```