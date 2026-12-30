

```python
"""
Annual Analogue (Seasonal Naive) forecast for weekly Illinois influenza hospital admissions.

Mechanism:
  - Compute target_end_date minus 365 days.
  - Find the observation in history closest to that date (within ±14 days).
  - Forecast = that observation's admissions value.
  - If no observation within ±14 days, use the mean of the 3 nearest observations.
  - Fallback (history < 53 rows): median of observations in the same calendar month ±1.

Applicability:
  - Primary model for long-lag origins (lag > 60 days) where no recent data exists.
  - Safe baseline for short-lag origins, leveraging stable annual periodicity.

Deviation note:
  - Uses 365-day offset as specified in the planner instructions. Since data is weekly
    (Saturdays), this may land 0-1 day off from the exact 52-week (364-day) analogue,
    but the ±14-day search window absorbs this.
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

    if n_rows < 53:
        # Fallback: median of observations in same calendar month ±1
        target_month = target_end_date.month
        months_in_range = {
            ((target_month - 1) % 12) + 1,
            target_month,
            ((target_month + 1) % 12) + 1,
        }
        mask = df["date"].dt.month.isin(months_in_range)
        if mask.sum() > 0:
            prediction = float(df.loc[mask, "admissions"].median())
        else:
            prediction = float(df["admissions"].median())
    else:
        # Main mechanism: annual analogue
        target_minus_1yr = target_end_date - pd.Timedelta(days=365)

        # Compute absolute date differences to the 1-year-prior target
        date_diffs = (df["date"] - target_minus_1yr).abs()
        closest_idx = date_diffs.idxmin()
        closest_diff = date_diffs[closest_idx]

        if closest_diff <= pd.Timedelta(days=14):
            # Within ±14 days: use that single observation
            prediction = float(df.loc[closest_idx, "admissions"])
        else:
            # No observation within ±14 days: mean of 3 nearest
            n_nearest = min(3, n_rows)
            nearest_indices = date_diffs.nsmallest(n_nearest).index
            prediction = float(df.loc[nearest_indices, "admissions"].mean())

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