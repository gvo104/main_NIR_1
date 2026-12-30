

```python
"""
EWMA-smoothed persistence blended with seasonal analogue for weekly Florida influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json.
  2. Compute lag_days = (target_end_date - last_obs_date).days.
  3. Persistence component: take the last min(5, len(df)) admission values.
     Compute EWMA with alpha_ew=0.5: start ewma=x[0], then for each subsequent x:
     ewma = 0.5*x + 0.5*ewma. Use final ewma as persistence_val.
     Fallback: if len(df)<2, persistence_val = last_obs_val.
  4. Seasonal component: find rows within ±14 days of target_end_date-364, take mean.
     If none, use closest row. If no rows at all, forecast=persistence_val.
  5. Alpha: short-lag (lag_days<=28): CV of last min(4,len) values,
     alpha=0.5 if CV>0.5 else 0.8. Long-lag: alpha=0.2.
  6. If seasonal_gap>21: forecast=persistence_val.
     Else: forecast=alpha*persistence_val+(1-alpha)*seasonal_analogue_val.
  7. Clip to [0,inf), write to ./working/prediction.json.

Key improvement over parent: replacing raw last_obs_val with EWMA of last 5
observations dampens single-week spikes while preserving recent level.

Control check trace:
  target_end_date = 2024-11-23, seasonal_target = 2023-11-25
  Last 5 values: [17, 135, 113, 101, 347]
  EWMA: 17 -> 76 -> 94.5 -> 97.75 -> 222.375
  persistence_val = 222.375
  Rows within ±14 days of 2023-11-25: 2023-11-11 (462), 2023-11-25 (701)
  seasonal_analogue_val = (462+701)/2 = 581.5
  seasonal_gap = 0
  lag_days = 14 (short-lag)
  Recent 4: [135, 113, 101, 347], CV≈0.578 > 0.5, alpha = 0.5
  forecast = 0.5*222.375 + 0.5*581.5 = 401.94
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

    # Step 2: last_obs
    last_obs = df.iloc[-1]
    last_obs_date = last_obs["date"]
    last_obs_val = float(last_obs["admissions"])

    # Step 3: Compute lag_days
    lag_days = (target_end_date - last_obs_date).days

    # Step 3 (child): EWMA-smoothed persistence
    n_ewma = min(5, len(df))
    recent_for_ewma = df["admissions"].iloc[-n_ewma:].values.astype(float)
    ewma = recent_for_ewma[0]
    for i in range(1, len(recent_for_ewma)):
        ewma = 0.5 * recent_for_ewma[i] + 0.5 * ewma
    persistence_val = ewma

    # Step 4: Find seasonal window average
    seasonal_target = target_end_date - pd.Timedelta(days=364)
    date_diffs = (df["date"] - seasonal_target).abs()

    # Find all rows within ±14 days of seasonal_target
    window_mask = date_diffs <= pd.Timedelta(days=14)
    window_rows = df[window_mask]

    if len(window_rows) >= 1:
        seasonal_analogue_val = float(window_rows["admissions"].mean())
        seasonal_gap = int((window_rows["date"] - seasonal_target).abs().min().days)
    else:
        # Fall back to single closest row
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
        forecast = persistence_val
    else:
        forecast = alpha * persistence_val + (1 - alpha) * seasonal_analogue_val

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