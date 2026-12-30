

```python
"""
Short-lag seasonal blend for weekly Florida influenza hospital admissions forecasting.

Mechanism:
- Compute gap = (target_end_date - last_observed_date).days
- If gap <= 60 days:
    Compute analogue_target = target_end_date - 364 days.
    Find the history row whose date is closest to analogue_target.
    If the minimum absolute date difference is <= 14 days, set analogue_value to
    that row's admissions; otherwise set analogue_value to the median of all admissions.
    prediction = 0.7 * last_value + 0.3 * analogue_value.
- If gap > 60 days:
    Keep the parent's 50/50 blend logic:
    prediction = 0.50 * last_value + 0.50 * analogue_value
    (with the same analogue-finding logic and median fallback).
- Fallback: if history has < 2 rows, use the single value.
- Clamp prediction to >= 0.

Rationale: At short lags (<= 60 days), the target week's seasonal position
(e.g. peak flu) provides information that pure persistence discards. Blending
70% persistence with 30% annual analogue should reduce MAE on origins where
the season is rising or falling, without materially hurting stable-season
origins where both signals agree.

Control check: For the supplied control input (gap=14, last=347, analogue=701),
prediction = 0.7*347 + 0.3*701 = 453.2, matching the expected value.

No material deviation from the planner direction.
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

    # Fallback: if history has fewer than 2 rows, use the single value
    if len(df) < 2:
        prediction = max(0.0, float(df.iloc[0]["admissions"]))
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Get last observation
    last_date = df.iloc[-1]["date"]
    last_value = float(df.iloc[-1]["admissions"])

    # Compute gap in calendar days
    gap = (target_end_date - last_date).days

    # Find the annual analogue value
    def find_analogue_value():
        analogue_target = target_end_date - pd.Timedelta(days=364)
        date_diffs = (df["date"] - analogue_target).abs()
        idx = date_diffs.idxmin()
        min_diff_days = date_diffs[idx].days
        if min_diff_days <= 14:
            return float(df.iloc[idx]["admissions"])
        else:
            return float(np.median(df["admissions"].values))

    if gap <= 60:
        # Short lag: blend 70% persistence + 30% annual analogue
        analogue_value = find_analogue_value()
        prediction = 0.7 * last_value + 0.3 * analogue_value
    else:
        # Long lag: keep parent's 50/50 blend
        analogue_value = find_analogue_value()
        prediction = 0.50 * last_value + 0.50 * analogue_value

    # Ensure finite and nonnegative
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```