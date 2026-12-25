

```python
"""
Seasonal Naive: Same Week Last Year

Mechanism: Forecast for target_end_date equals the admissions value observed
52 weeks (364 days) prior, found by calendar-date alignment in history.csv.

Applicability: Works for both short-lag and long-lag origins because it only
requires one prior-year observation at the matching seasonal position.

Fallbacks:
- If no row within ±14 days of target_minus_52w: mean of nearest rows on either side.
- If history has fewer than 53 rows: mean of rows whose day-of-year is within
  ±10 days of target's day-of-year (with year wrap-around).

No material deviation from the planner direction.
"""

import json
import os
import numpy as np
import pandas as pd
from datetime import timedelta


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Compute the date 52 weeks before target
    target_minus_52w = target_end_date - timedelta(days=364)

    if len(df) >= 53:
        # Main path: find the row closest to target_minus_52w
        date_diff_days = (df["date"] - target_minus_52w).dt.days.abs()
        closest_idx = date_diff_days.idxmin()
        closest_diff = int(date_diff_days.loc[closest_idx])

        if closest_diff <= 14:
            prediction = float(df.loc[closest_idx, "admissions"])
        else:
            # No row within ±14 days: use mean of nearest rows on either side
            before = df[df["date"] < target_minus_52w]
            after = df[df["date"] > target_minus_52w]

            if len(before) > 0 and len(after) > 0:
                val_before = float(before.iloc[-1]["admissions"])
                val_after = float(after.iloc[0]["admissions"])
                prediction = (val_before + val_after) / 2.0
            elif len(before) > 0:
                prediction = float(before.iloc[-1]["admissions"])
            elif len(after) > 0:
                prediction = float(after.iloc[0]["admissions"])
            else:
                # All rows on one side (shouldn't happen given data spans)
                prediction = float(df["admissions"].mean())
    else:
        # Fallback for short history: day-of-year matching with wrap-around
        target_doy = target_end_date.dayofyear
        df_doy = df["date"].dt.dayofyear
        doy_diff = (df_doy - target_doy).abs()
        doy_diff_wrapped = np.minimum(doy_diff, 365 - doy_diff)

        mask = doy_diff_wrapped <= 10
        if mask.sum() > 0:
            prediction = float(df.loc[mask, "admissions"].mean())
        else:
            # No rows within ±10 days of target day-of-year
            prediction = float(df["admissions"].mean())

    # Enforce nonnegative and finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```