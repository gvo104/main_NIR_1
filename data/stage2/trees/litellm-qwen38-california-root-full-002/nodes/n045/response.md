

```python
#!/usr/bin/env python3
"""
Multi-year seasonal position mean for long-gap forecasting of weekly California
influenza hospital admissions.

Mechanism:
- Short-gap case (gap_days <= 28, n >= 3): Seasonal ratio scaling (unchanged from parent).
  (1) A = observation closest to (target_end_date - 364 days) within 14 days
  (2) B = observation closest to (last_obs_date - 364 days) within 14 days
  (3) If both A and B are found and B > 0: forecast = last_obs * (A / B)
  (4) Fallback: persistence (last observation value)

- Long-gap case (gap_days > 28 or n < 3): Multi-year seasonal position mean.
  (1) For y = 1, 2, 3: window_center_y = target_end_date - 364*y days
  (2) Collect all observations whose date falls within ±14 days of window_center_y
  (3) If total collected >= 2: forecast = mean of all collected values
  (4) If exactly 1 collected: forecast = that value
  (5) If 0 collected: fall back to parent's 50/50 blend of annual analogue
     and same-calendar-month mean

Rationale: The parent's same-month mean includes observations up to 2 weeks
away in seasonal position, diluting the signal. This direction uses a tighter
±14-day window around the exact seasonal position across multiple prior years,
yielding a more precise seasonal reference.

The forecast is clipped to be nonnegative and finite.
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
    last_obs = float(df["admissions"].iloc[-1])
    gap_days = (target_end_date - last_date).days
    n = len(df)

    if gap_days <= 28 and n >= 3:
        # Short-gap: Seasonal ratio scaling (unchanged from parent)
        target_minus_364 = target_end_date - pd.Timedelta(days=364)
        diffs_a = (df["date"] - target_minus_364).abs()
        idx_a = diffs_a.idxmin()
        min_diff_a = diffs_a.loc[idx_a]

        if min_diff_a <= pd.Timedelta(days=14):
            A = float(df["admissions"].iloc[idx_a])
        else:
            A = None

        last_obs_minus_364 = last_date - pd.Timedelta(days=364)
        diffs_b = (df["date"] - last_obs_minus_364).abs()
        idx_b = diffs_b.idxmin()
        min_diff_b = diffs_b.loc[idx_b]

        if min_diff_b <= pd.Timedelta(days=14):
            B = float(df["admissions"].iloc[idx_b])
        else:
            B = None

        if A is not None and B is not None and B > 0:
            forecast = last_obs * (A / B)
        else:
            forecast = last_obs
    else:
        # Long-gap: Multi-year seasonal position mean
        collected = []
        for y in range(1, 4):
            window_center = target_end_date - pd.Timedelta(days=364 * y)
            window_start = window_center - pd.Timedelta(days=14)
            window_end = window_center + pd.Timedelta(days=14)
            mask = (df["date"] >= window_start) & (df["date"] <= window_end)
            rows = df[mask]
            for _, row in rows.iterrows():
                collected.append(float(row["admissions"]))

        if len(collected) >= 2:
            forecast = float(np.mean(collected))
        elif len(collected) == 1:
            forecast = collected[0]
        else:
            # Fallback: parent's original long-gap logic (50/50 blend)
            target_minus_364 = target_end_date - pd.Timedelta(days=364)
            diffs = (df["date"] - target_minus_364).abs()
            idx = diffs.idxmin()
            min_diff = diffs.loc[idx]

            if min_diff <= pd.Timedelta(days=14):
                analogue = float(df["admissions"].iloc[idx])
            else:
                k = min(4, n)
                analogue = float(df["admissions"].iloc[-k:].mean())

            target_month = target_end_date.month
            same_month_mask = df["date"].dt.month == target_month
            same_month_rows = df[same_month_mask]

            if len(same_month_rows) >= 2:
                seasonal_mean = float(same_month_rows["admissions"].mean())
            else:
                seasonal_mean = analogue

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