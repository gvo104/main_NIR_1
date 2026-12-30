

```python
"""
Two-week blend for short-lag origins: weekly Florida influenza hospital admissions.

Mechanism:
1. Read task.json for target_end_date; read history.csv, sort by date.
2. If history empty, write 0.0 and exit.
3. Compute last_obs_date, last_obs, gap_days = (target_end_date - last_obs_date).days.
4. If gap_days <= 28 and n >= 2: forecast = 0.7 * last_obs + 0.3 * second_last_obs.
5. If gap_days <= 28 and n == 1: forecast = last_obs.
6. If gap_days > 28: forecast = mean of last min(8, n) observations.
7. Clamp forecast to max(0.0, forecast).
8. Write {"prediction": forecast} to ./working/prediction.json.

Rationale:
For short-lag origins, the most recent observation carries a strong persistence signal,
but single-week spikes or dips can lead to over/under-estimation. Blending 70% of
the most recent week with 30% of the prior week provides a conservative hedge while
still being dominated by the latest observation. For long-lag origins, using the
mean of the last 8 observations smooths over recent volatility and provides a
reasonable central tendency estimate when the target is far in the future.

Deviation from parent: The parent used pure persistence for short-lag and
max(last_obs, annual_analogue) for long-lag. This implementation uses a 70/30
blend for short-lag and a trailing 8-week mean for long-lag, following the
selected planner direction n011-d001.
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
        # Long lag: mean of last min(8, n) observations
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