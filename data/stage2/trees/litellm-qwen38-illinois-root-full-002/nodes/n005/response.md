

```python
"""
Lag-decay blend: weighted interpolation between recent level and seasonal analogue.

Mechanism:
  - Compute target_lag_days from last observation date to target_end_date.
  - Compute recent_level = mean of the last min(4, n_rows) admissions values.
  - Compute seasonal_analogue: target_end_date - 365 days, find closest observation
    within ±14 days (use its value), else mean of 3 nearest.
    If n_rows < 53, use median of same-calendar-month ±1 observations.
  - Compute weight w = clip(1.0 - (target_lag_days - 14) / 150.0, 0.0, 1.0).
    At lag=14, w=1.0 (pure recent). At lag=164, w=0.0 (pure seasonal).
  - prediction = w * recent_level + (1 - w) * seasonal_analogue.

Applicability:
  - For short lags (≤14 days), the recent level dominates, capturing current epidemic state.
  - For long lags (≥164 days), the seasonal analogue dominates, leveraging annual periodicity.
  - For intermediate lags, a smooth linear blend provides robustness at boundaries.

Deviation note:
  - None from the planner instructions. Implementation follows the specified formula exactly.
  - Uses 365-day offset for the seasonal analogue; the ±14-day search window absorbs
    the 1-day difference from an exact 52-week (364-day) offset.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    if n_rows == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_obs_date).days

        # Compute recent level: mean of last min(4, n_rows) observations
        n_recent = min(4, n_rows)
        recent_level = float(df["admissions"].iloc[-n_recent:].mean())

        # Compute seasonal analogue
        if n_rows < 53:
            # Fallback for short history: median of same calendar month ±1
            target_month = target_end_date.month
            months_in_range = {
                ((target_month - 1) % 12) + 1,
                target_month,
                ((target_month + 1) % 12) + 1,
            }
            mask = df["date"].dt.month.isin(months_in_range)
            if mask.sum() > 0:
                seasonal_analogue = float(df.loc[mask, "admissions"].median())
            else:
                seasonal_analogue = float(df["admissions"].median())
        else:
            # Main mechanism: find observation closest to target_end_date - 365 days
            target_minus_1yr = target_end_date - pd.Timedelta(days=365)
            date_diffs = (df["date"] - target_minus_1yr).abs()
            closest_idx = date_diffs.idxmin()
            closest_diff = date_diffs[closest_idx]

            if closest_diff <= pd.Timedelta(days=14):
                seasonal_analogue = float(df.loc[closest_idx, "admissions"])
            else:
                # No observation within ±14 days: mean of 3 nearest
                n_nearest = min(3, n_rows)
                nearest_indices = date_diffs.nsmallest(n_nearest).index
                seasonal_analogue = float(df.loc[nearest_indices, "admissions"].mean())

        # Compute blend weight: decays linearly from 1.0 at lag=14 to 0.0 at lag=164
        w = float(np.clip(1.0 - (target_lag_days - 14) / 150.0, 0.0, 1.0))

        # Blend recent level and seasonal analogue
        prediction = w * recent_level + (1.0 - w) * seasonal_analogue

    # Ensure finite and nonnegative
    if not np.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```