

```python
#!/usr/bin/env python3
"""
Trend-adjusted last observation for short-lag forecasting of weekly California
influenza hospital admissions.

Mechanism:
- Short-lag (gap <= 28 days): If at least 2 observations are available,
  forecast = last_admissions + 0.3 * (last_admissions - prev_admissions).
  This captures momentum from the most recent two weeks. If only 1
  observation exists, fall back to plain persistence (last_admissions).
- Long-lag (gap > 28 days): Use the annual analogue (target_end_date - 364
  days) as the forecast, finding the closest history row within 14 days.
  Fallbacks: median of last 4 observations, then single last observation.

Applicability: Works across all 35 rolling origins where the last observation
can be up to 203 days before the target date. The trend component (beta=0.3)
is designed to reduce MAE on the 28 short-lag origins where the season is
building and pure persistence underestimates the next week.

Control check: With last=142 (2024-11-09) and prev=89 (2024-11-02),
gap=14 days -> forecast = 142 + 0.3*(142-89) = 157.9.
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
        # Short-lag: trend-adjusted last observation
        if len(df) >= 2:
            prev_admissions = float(df["admissions"].iloc[-2])
            forecast = last_admissions + 0.3 * (last_admissions - prev_admissions)
        else:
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