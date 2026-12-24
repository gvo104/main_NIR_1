

```python
#!/usr/bin/env python3
"""
Naive Last Observation with Long-Lag Fallback for weekly California influenza
hospital admissions forecasting.

Mechanism:
- Short-lag (gap <= 28 days): use the most recent observation as the forecast.
  Level persistence dominates over seasonal change at 1-2 week horizons.
- Long-lag (gap > 28 days): use the annual analogue (target_end_date - 364 days)
  as the forecast, finding the closest history row within 14 days.
- Fallbacks: median of last 4 observations, then single last observation.

Applicability: Works across all 35 rolling origins where the last observation
can be up to 203 days before the target date.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Get last observation
    last_row = df.iloc[-1]
    last_date = last_row["date"]
    last_admissions = float(last_row["admissions"])

    gap_days = (target_end_date - last_date).days

    if gap_days <= 28:
        # Short-lag: level persistence
        forecast = last_admissions
    else:
        # Long-lag: annual analogue
        analogue_date = target_end_date - pd.Timedelta(days=364)

        # Find closest row to analogue_date within 14 days
        date_diffs = (df["date"] - analogue_date).abs()
        min_diff_idx = date_diffs.idxmin()
        min_diff = date_diffs.loc[min_diff_idx]

        if min_diff <= pd.Timedelta(days=14):
            forecast = float(df.loc[min_diff_idx, "admissions"])
        else:
            # Fallback: median of last 4 observations
            n = len(df)
            if n >= 4:
                forecast = float(df["admissions"].iloc[-4:].median())
            else:
                forecast = last_admissions

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = max(0.0, last_admissions)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```