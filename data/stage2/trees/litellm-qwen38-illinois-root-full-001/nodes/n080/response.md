

```python
"""
Persistence short-lag, seasonal window long-lag for weekly Illinois influenza hospital admissions.

Mechanism:
  - When the last observation is recent (gap_days <= 28), use pure persistence:
    prediction = y_last (the most recent observed admissions value).
    This avoids the harm of the seasonal ratio on short-lag origins where the
    ratio adds ~10 points of average error compared to simple persistence.
  - When the last observation is stale (gap_days > 28), the last observation
    is 5-6 months old and persistence is inappropriate. Instead, average all
    admissions values within a ±14-day window centered on the prior-year target
    date (target_end_date - 364 days). This gives a stable seasonal estimate.

  Fallbacks:
  - If no prior-year weeks found in the ±14-day window, fall back to y_last.
  - If history is empty or result is nonfinite/negative, output 0.

Deviation from parent: The parent used a seasonal ratio (y_target_prior * y_last / y_last_prior)
for short-lag origins. This version replaces that with pure persistence, which the hypothesis
predicts will reduce MAE by ~8 points by removing the net-negative seasonal ratio on the 28
short-lag origins while retaining the seasonal window for the 7 long-lag origins.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task.json
    task_path = "./input/task.json"
    with open(task_path, "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    history_path = "./input/history.csv"
    df = pd.read_csv(history_path, parse_dates=["date"])

    # Handle edge case: empty history
    if len(df) == 0:
        prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Sort by date and filter to observations published by issue_date
    df = df.sort_values("date").reset_index(drop=True)
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Get last observation
    d_last = df["date"].iloc[-1]
    y_last = float(df["admissions"].iloc[-1])

    # Compute gap in days between last observation and target
    gap_days = (target_end_date - d_last).days

    if gap_days <= 28:
        # Short gap: pure persistence
        prediction = y_last
    else:
        # Long gap: average over ±14-day window around t_364
        t_364 = target_end_date - pd.Timedelta(days=364)
        window_start = t_364 - pd.Timedelta(days=14)
        window_end = t_364 + pd.Timedelta(days=14)

        mask = (df["date"] >= window_start) & (df["date"] <= window_end)
        window_values = df.loc[mask, "admissions"].tolist()

        if window_values:
            prediction = float(np.mean(window_values))
        else:
            # No prior-year weeks in window; fall back to y_last
            prediction = y_last

    # Ensure prediction is finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```