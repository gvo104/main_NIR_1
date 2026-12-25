

```python
#!/usr/bin/env python3
"""
Persistence Short-Gap with Min-of-Persistence-and-Analogue for Long-Gap
weekly California influenza hospital admissions forecasting.

Mechanism:
- Short-gap case (gap_days <= 28): Use the last observation (persistence)
  as the forecast. This is the simplest and most robust baseline when the
  target date is close to the last available observation.

- Long-gap case (gap_days > 28): Find the annual-analogue observation
  (row whose date is closest to target_end_date - 364 days). If within
  14 days, use that row's admissions as the analogue. Otherwise, fall
  back to the last observation. The forecast is min(last_observation,
  analogue), which caps the persistence value when the previous year's
  same-period value is lower (e.g., early-October targets where flu
  admissions decline from the spring peak), while remaining neutral
  (equal to persistence) when the analogue is higher (e.g., November
  targets where winter peak exceeds spring levels).

- Fallback for empty history: 0.0
- Fallback for no valid analogue: persistence (last observation)

Deviation from parent (n009): The parent used a two-week average for
short-gap and a 50/50 blend of analogue and seasonal-mean for long-gap.
This implementation uses pure persistence for short-gap (simpler, avoids
the risk of the two-week average being pulled by a declining trend) and
a conservative min(persistence, analogue) cap for long-gap (targets the
specific overestimation problem when spring-persistence exceeds the
previous year's autumn/winter level).
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    history_path = "./input/history.csv"
    task_path = "./input/task.json"
    output_path = "./working/prediction.json"

    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    os.makedirs("./working", exist_ok=True)

    n = len(df)

    if n == 0:
        forecast = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_obs = float(df["admissions"].iloc[-1])
        gap_days = (target_end_date - last_date).days

        if gap_days <= 28:
            # Short-gap: persistence
            forecast = last_obs
        else:
            # Long-gap: min(persistence, annual analogue)
            target_minus_364 = target_end_date - pd.Timedelta(days=364)
            diffs = (df["date"] - target_minus_364).abs()
            idx = diffs.idxmin()
            min_diff = diffs.loc[idx]

            if min_diff <= pd.Timedelta(days=14):
                analogue = float(df["admissions"].iloc[idx])
            else:
                # No valid analogue within 14 days: fallback to persistence
                analogue = last_obs

            forecast = min(last_obs, analogue)

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

    prediction = {"prediction": float(forecast)}
    with open(output_path, "w") as f:
        json.dump(prediction, f)


if __name__ == "__main__":
    main()
```