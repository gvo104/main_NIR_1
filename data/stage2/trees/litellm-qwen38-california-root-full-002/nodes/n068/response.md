

```python
#!/usr/bin/env python3
"""
Multi-horizon adaptive momentum for weekly California influenza hospital
admissions forecasting.

Mechanism:
- Short-lag (gap <= 28 days):
  Compare 1-week momentum (m1 = y[-1] - y[-2]) with 4-week momentum
  (m4 = (y[-1] - y[-5]) / 4.0) to determine if the trend is accelerating,
  decelerating, or mixed.
  - Accelerating (same sign, |m1| > |m4|): forecast = y[-1] + 0.6 * m1
  - Decelerating (same sign, |m1| <= |m4|): forecast = y[-1] + 0.3 * m1
  - Mixed (opposite signs or either is zero): forecast = y[-1] (persistence)

- Long-lag (gap > 28 days):
  Use annual analogue (target_end_date - 364 days). Find closest history row
  within 14 days. Fallbacks: median of last 4 observations, then last
  observation.

Rationale: The parent's 8-week OLS trend (MAE 683.04) overfits local noise
compared to simpler approaches. An adaptive rule that modulates extrapolation
strength based on momentum consistency (1-week vs 4-week) should respond
better to regime changes in the flu season without over-extrapolating.

Deviation: None. Implementation follows the direction instructions exactly.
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
    n = len(df)
    y = df["admissions"].values.astype(float)

    if gap_days <= 28:
        # Short-lag: adaptive momentum
        if n < 5:
            forecast = last_admissions
        else:
            m1 = y[-1] - y[-2]
            m4 = (y[-1] - y[-5]) / 4.0

            if (m1 > 0 and m4 > 0) or (m1 < 0 and m4 < 0):
                # Same sign (both positive or both negative)
                if abs(m1) > abs(m4):
                    # Accelerating
                    forecast = y[-1] + 0.6 * m1
                else:
                    # Decelerating/steady
                    forecast = y[-1] + 0.3 * m1
            else:
                # Mixed (opposite signs or either is zero)
                forecast = y[-1]
    else:
        # Long-lag: annual analogue
        analogue_date = target_end_date - pd.Timedelta(days=364)

        date_diffs = (df["date"] - analogue_date).abs()
        min_diff_idx = date_diffs.idxmin()
        min_diff = date_diffs.loc[min_diff_idx]

        if min_diff <= pd.Timedelta(days=14):
            forecast = float(df.loc[min_diff_idx, "admissions"])
        else:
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