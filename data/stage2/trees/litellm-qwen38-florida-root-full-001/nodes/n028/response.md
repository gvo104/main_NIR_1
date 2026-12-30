

```python
"""
Lag-adaptive persistence-seasonal blend for weekly Florida influenza hospital admissions.

Mechanism:
1. Read target_end_date from task.json and history from history.csv (sorted by date).
2. Compute gap_days = (target_end_date - last_obs_date).days.
3. persistence_value = admissions of the last observation row.
4. seasonal_value = admissions of the history row whose date is closest to
   (target_end_date - 364 days), provided that row is within 21 days of the
   analogue date; otherwise use the median of all admissions.
5. weight = max(0.0, 1.0 - gap_days / 90.0), giving full persistence weight
   for gap=0 and zero persistence weight for gap >= 90.
6. prediction = weight * persistence_value + (1.0 - weight) * seasonal_value.

Applicability: In short-lag origins (gap <= 30 days), the last observation is a
strong predictor and the blend is dominated by persistence. In long-lag origins
(gap >= 100 days), the last observation is stale and the 1-year seasonal analogue
dominates. The smooth linear weight transition avoids a hard threshold.

Fallbacks:
- If fewer than 5 rows, use median of all admissions.
- If no row within 21 days of the 1-year analogue, seasonal_value = median.
- If prediction is not finite or negative, use median of all admissions.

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

    # Fallback: insufficient history
    if n_rows < 5:
        prediction = float(df["admissions"].median())
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Compute gap_days
    last_obs_date = df["date"].iloc[-1]
    gap_days = (target_end_date - last_obs_date).days

    # Persistence value: last observation
    persistence_value = float(df["admissions"].iloc[-1])

    # Seasonal value: row closest to (target_end_date - 364 days)
    analogue_date = target_end_date - pd.Timedelta(days=364)
    date_diffs = (df["date"] - analogue_date).abs()
    closest_idx = date_diffs.idxmin()
    closest_date = df["date"].iloc[closest_idx]
    closest_diff_days = abs((closest_date - analogue_date).days)

    if closest_diff_days <= 21:
        seasonal_value = float(df["admissions"].iloc[closest_idx])
    else:
        seasonal_value = float(df["admissions"].median())

    # Compute weight: full persistence at gap=0, zero at gap>=90
    weight = max(0.0, 1.0 - gap_days / 90.0)

    # Blend
    prediction = weight * persistence_value + (1.0 - weight) * seasonal_value

    # Safety check
    if not np.isfinite(prediction) or prediction < 0:
        prediction = float(df["admissions"].median())

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(prediction)}, f)


if __name__ == "__main__":
    main()
```