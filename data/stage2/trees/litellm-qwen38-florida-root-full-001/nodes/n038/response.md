

```python
"""
Seasonal window average blend of persistence and seasonal analogue for weekly Florida influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json.
  2. Compute lag_days = (target_end_date - last_obs_date).days.
  3. Compute seasonal_target = target_end_date - 364 days.
  4. Find all rows where |date - seasonal_target| <= 14 days.
     - If count >= 1: seasonal_analogue_val = mean of admissions in those rows.
       seasonal_gap = minimum |date - seasonal_target| among those rows.
     - If count == 0: fall back to single closest row (parent behavior).
       seasonal_gap = distance to that single closest row.
     - If no rows at all: forecast = last_obs_val (pure persistence).
  5. Alpha logic (same as parent):
     - Short-lag (lag_days <= 28): compute CV of last min(4, len) values.
       If CV > 0.5, alpha = 0.5; else alpha = 0.8.
     - Long-lag (lag_days > 28): alpha = 0.2.
  6. If seasonal_gap > 21 days: forecast = last_obs_val (pure persistence).
     Else: forecast = alpha * last_obs_val + (1 - alpha) * seasonal_analogue_val.
  7. Clip to [0, inf). Write to ./working/prediction.json.

Applicability: Both short-lag and long-lag origins.
The key improvement over the parent is averaging all rows within a ±14-day window
around the seasonal target date, rather than using a single closest row. This
reduces noise from a single anomalous week and provides a more stable seasonal
level estimate.

Control check trace:
  target_end_date = 2024-11-23, seasonal_target = 2023-11-25
  Rows within ±14 days: 2023-11-11 (462), 2023-11-25 (701)
  seasonal_analogue_val = (462 + 701) / 2 = 581.5
  seasonal_gap = 0 (exact match on 2023-11-25)
  last_obs = 347 (2024-11-09), lag_days = 14 (short-lag)
  Recent 4: [135, 113, 101, 347], mean=174, std≈100.6, CV≈0.578 > 0.5
  alpha = 0.5
  forecast = 0.5 * 347 + 0.5 * 581.5 = 464.25
"""

import json
import os
import pandas as pd
import numpy as np


def main():
    # Read inputs
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open("./input/task.json") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Handle edge case: fewer than 2 rows
    if len(df) < 2:
        forecast = float(df.iloc[-1]["admissions"]) if len(df) == 1 else 0.0
        if not np.isfinite(forecast) or forecast < 0:
            forecast = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": forecast}, f)
        return

    # Step 2: last_obs = last row
    last_obs = df.iloc[-1]
    last_obs_date = last_obs["date"]
    last_obs_val = float(last_obs["admissions"])

    # Step 3: Compute lag_days
    lag_days = (target_end_date - last_obs_date).days

    # Step 4: Find seasonal window average
    seasonal_target = target_end_date - pd.Timedelta(days=364)
    date_diffs = (df["date"] - seasonal_target).abs()

    # Find all rows within ±14 days of seasonal_target
    window_mask = date_diffs <= pd.Timedelta(days=14)
    window_rows = df[window_mask]

    if len(window_rows) >= 1:
        seasonal_analogue_val = float(window_rows["admissions"].mean())
        # seasonal_gap is the minimum distance among rows in the window
        seasonal_gap = int((window_rows["date"] - seasonal_target).abs().min().days)
    else:
        # Fall back to single closest row (parent behavior)
        idx = date_diffs.idxmin()
        seasonal_analogue_val = float(df.loc[idx, "admissions"])
        seasonal_gap = int(date_diffs.min().days)

    # Step 5: Determine alpha based on lag and volatility
    if lag_days <= 28:
        # Short-lag: volatility-adaptive alpha
        n_vals = min(4, len(df))
        recent_values = df["admissions"].iloc[-n_vals:].values.astype(float)
        if len(recent_values) >= 2 and np.mean(recent_values) > 0:
            cv = np.std(recent_values) / np.mean(recent_values)  # population std
            if cv > 0.5:
                alpha = 0.5
            else:
                alpha = 0.8
        else:
            alpha = 0.8
    else:
        # Long-lag: fixed alpha
        alpha = 0.2

    # Step 6: Compute forecast
    if seasonal_gap > 21:
        # No reliable seasonal analogue, use pure persistence
        forecast = last_obs_val
    else:
        forecast = alpha * last_obs_val + (1 - alpha) * seasonal_analogue_val

    # Step 7: Ensure finite and nonnegative
    forecast = float(forecast)
    if not np.isfinite(forecast) or forecast < 0:
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```