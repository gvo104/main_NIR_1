

```python
"""
Damped seasonal nudge for long-lag origins: weekly Florida influenza hospital admissions.

Mechanism:
1. Read ./input/task.json for target_end_date; read ./input/history.csv, parse dates, sort ascending.
2. If empty, write 0.0 and exit.
3. Compute gap_days = (target_end_date - last_obs_date).days.
4. If gap_days <= 28: forecast = last_obs (persistence).
5. If gap_days > 28:
   a) analogue_date = target_end_date - 364 days
   b) same_week_ly_date = last_obs_date - 364 days
   c) Search history for exact date matches. If both found:
      seasonal_delta = analogue_value - same_week_ly_value
      forecast = last_obs + 0.15 * max(0.0, seasonal_delta)
      If either date not found in history: forecast = last_obs (persistence fallback).
6. Clamp forecast = max(0.0, forecast).
7. Write {"prediction": forecast} to ./working/prediction.json.

Rationale:
For long-lag origins where the last observation is in late spring (end-of-season),
the last observation modestly underestimates the November target because flu
admissions rise from spring into winter. A heavily damped (15%) year-over-year
seasonal delta, applied only when positive, nudges the forecast upward without
the large overshoot seen with the raw annual analogue or the 8-week mean.

The parent's 8-week mean (MAE 418.57) and raw annual analogue (MAE 416.54) both
overshoot relative to pure persistence (407.74) on long-lag origins. A 15% damped
adjustment lands in the intermediate zone with less variance.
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

    # Compute gap
    last_obs_date = df.iloc[-1]["date"]
    last_obs = float(df.iloc[-1]["admissions"])
    gap_days = (target_end_date - last_obs_date).days

    if gap_days <= 28:
        # Short lag: use persistence
        forecast = last_obs
    else:
        # Long lag: damped seasonal nudge
        analogue_date = target_end_date - pd.Timedelta(days=364)
        same_week_ly_date = last_obs_date - pd.Timedelta(days=364)

        # Search for exact date matches in history
        analogue_row = df[df["date"] == analogue_date]
        same_week_ly_row = df[df["date"] == same_week_ly_date]

        if len(analogue_row) > 0 and len(same_week_ly_row) > 0:
            analogue_value = float(analogue_row.iloc[0]["admissions"])
            same_week_ly_value = float(same_week_ly_row.iloc[0]["admissions"])
            seasonal_delta = analogue_value - same_week_ly_value
            forecast = last_obs + 0.15 * max(0.0, seasonal_delta)
        else:
            # Fallback to persistence when either reference date is missing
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