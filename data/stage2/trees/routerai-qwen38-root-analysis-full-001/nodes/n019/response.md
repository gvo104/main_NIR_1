```python
"""
Lag-decayed persistence and seasonal blend for weekly US influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json. Parse target_end_date.
  2. If history is empty, write prediction 0.
  3. Compute t52 = target_end_date - 364 days (52 weeks).
  4. Find the nearest observation to t52 using pandas get_indexer method='nearest'.
     If the nearest observation is within 14 days of t52, use its value as y52.
     Otherwise, set y52 = last_val (persistence fallback for seasonal component).
  5. Compute lag_days = (target_end_date - last_date).days.
     If not finite or negative, use task.get('target_lag_days', 14).
     Clamp to max(0, lag_days).
  6. Compute weight = 14 / (14 + lag_days).
     This gives weight=1 (full seasonal) when lag=0, and weight→0 (full persistence) as lag→∞.
  7. pred = (1 - weight) * last_val + weight * y52.
  8. Clamp to non-negative finite value. Write to ./working/prediction.json.

Rationale: The 52-week seasonal point becomes less reliable as the calendar gap from
the last observation grows. Blending toward persistence with weight 14/(14+lag)
reduces MAE for long-lag origins while retaining seasonal signal for short leads.
The parent (pure seasonal naive with 14-day threshold) has MAE 9214; the ancestor
persistence baseline has MAE 6333. This blend should perform better than both by
adapting to the staleness of available data.
"""

import json
import os
import math
import pandas as pd


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    if n == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    dates = pd.DatetimeIndex(df["date"].values)
    values = df["admissions"].values.astype(float)

    last_date = dates[-1]
    last_val = values[-1]

    # Compute 52-week target
    target_52w = target_end_date - pd.Timedelta(days=364)

    # Find nearest observation to target_52w
    idx = dates.get_indexer([target_52w], method="nearest")[0]
    if idx is not None and 0 <= idx < n:
        ref_date = dates[idx]
        diff_days = abs((ref_date - target_52w).days)
        if diff_days <= 14:
            y52 = values[idx]
        else:
            y52 = last_val
    else:
        y52 = last_val

    # Compute lag_days
    lag_days = (target_end_date - last_date).days
    if not math.isfinite(lag_days) or lag_days < 0:
        lag_days = task.get("target_lag_days", 14)
    lag_days = max(0, lag_days)

    # Compute blend weight
    weight = 14.0 / (14.0 + lag_days)

    # Blend
    pred = (1.0 - weight) * last_val + weight * y52

    # Clamp
    if not math.isfinite(pred) or pred < 0:
        pred = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(pred)}, f)


if __name__ == "__main__":
    main()
```