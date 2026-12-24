

```python
#!/usr/bin/env python3
"""
Persistence for Short-Gap with Seasonal-Analogue Blend for Long-Gap
weekly California influenza hospital admissions forecasting.

Mechanism:
- Short-gap case (gap_days <= 28 and n >= 3): Use the last observation
  (persistence) as the forecast. This avoids over/under-shoot from trend
  extrapolation during the noisy rising phase of flu season.

- Long-gap case (gap_days > 28 or n < 3): Blend the annual-analogue
  observation (closest date to target_end_date - 364 days within 14 days)
  50/50 with the mean of all same-calendar-month observations across all
  available years in history. If no annual analogue is within 14 days,
  the analogue is set to the mean of the last 4 observations. If fewer
  than 2 same-month rows exist, the blend reduces to the analogue alone.

The forecast is clipped to be nonnegative and finite.

Deviation from parent (n009): The parent used a damped trend (phi=0.7)
for the short-gap case. This implementation replaces that with simple
persistence (last observation), which the planner direction hypothesizes
will reduce MAE on the 28 short-gap origins by eliminating trend
extrapolation error.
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

    last_date = df["date"].iloc[-1]
    gap_days = (target_end_date - last_date).days
    n = len(df)

    if gap_days <= 28 and n >= 3:
        # Persistence: use the last observation as the forecast
        forecast = float(df["admissions"].iloc[-1])
    else:
        # Long-gap: blend annual analogue with multi-year seasonal mean

        # Step 1: Find annual analogue (closest to target_end_date - 364 days)
        target_minus_364 = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - target_minus_364).abs()
        idx = diffs.idxmin()
        min_diff = diffs.loc[idx]

        if min_diff <= pd.Timedelta(days=14):
            analogue = float(df["admissions"].iloc[idx])
        else:
            # No close annual analogue; use mean of last 4 observations
            k = min(4, n)
            analogue = float(df["admissions"].iloc[-k:].mean())

        # Step 2: Find same-calendar-month observations
        target_month = target_end_date.month
        same_month_mask = df["date"].dt.month == target_month
        same_month_rows = df[same_month_mask]

        # Step 3: Compute seasonal mean or fall back to analogue
        if len(same_month_rows) >= 2:
            seasonal_mean = float(same_month_rows["admissions"].mean())
        else:
            # Fewer than 2 same-month rows: seasonal_mean = analogue
            seasonal_mean = analogue

        # Step 4: Blend 50/50
        forecast = 0.5 * analogue + 0.5 * seasonal_mean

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