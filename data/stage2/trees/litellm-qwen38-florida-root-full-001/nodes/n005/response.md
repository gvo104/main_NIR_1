

```python
"""
Damped ratio-scaled annual analogue for weekly Florida influenza hospital admissions.

Mechanism:
1. Compute the annual analogue: find the admissions value at the calendar position
   one year before target_end_date (target_end_date - 364 days, preserving day-of-week).
2. Scale the analogue by a damped ratio of this year's recent level to last year's
   same-period level. The damped ratio = 0.5 + 0.5 * (recent_mean / baseline_mean),
   which prevents extreme scaling while still capturing year-to-year intensity shifts.

Applicability: Works in both short-lag and long-lag regimes. In long-lag where
recent data is stale, the seasonal position from last year is the dominant signal,
and the ratio adjustment captures whether the current season is running stronger
or weaker than the prior year.

Fallbacks:
- If history has fewer than 53 rows, use the median of all observations.
- If baseline_mean == 0 (no meaningful prior-year baseline), use raw analogue.
- If prediction is not finite or negative, use median.

No material deviation from the assigned direction.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task.json for target_end_date
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    if n_rows < 53:
        # Fallback: insufficient history, use median
        prediction = float(df["admissions"].median())
    else:
        # Step 3: Compute analogue date: target_end_date - 364 days (52 weeks)
        analogue_date = target_end_date - pd.Timedelta(days=364)

        # Find the row in history with date closest to analogue_date
        date_diffs = (df["date"] - analogue_date).abs()
        min_diff_idx = int(date_diffs.idxmin())
        analogue_value = float(df.loc[min_diff_idx, "admissions"])

        # Step 4: Compute recent_mean = mean of the last 4 admissions values
        n_recent = min(4, n_rows)
        recent_mean = float(df["admissions"].iloc[-n_recent:].mean())

        # Step 5: Compute ref_date = last observation date - 364 days
        ref_date = df["date"].iloc[-1] - pd.Timedelta(days=364)

        # Find the 4 rows in history with dates closest to ref_date
        ref_date_diffs = (df["date"] - ref_date).abs()
        n_baseline = min(4, n_rows)
        baseline_indices = ref_date_diffs.nsmallest(n_baseline).index
        baseline_mean = float(df.loc[baseline_indices, "admissions"].mean())

        # Step 6: Compute damped ratio and scaled prediction
        if baseline_mean > 0:
            ratio = recent_mean / baseline_mean
            damped_ratio = 0.5 + 0.5 * ratio
            prediction = max(0.0, analogue_value * damped_ratio)
        else:
            # Step 7: Fallback to raw analogue when baseline is zero
            prediction = analogue_value

    # Step 8: Safety check
    if not np.isfinite(prediction) or prediction < 0:
        prediction = float(df["admissions"].median())

    # Step 9: Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```