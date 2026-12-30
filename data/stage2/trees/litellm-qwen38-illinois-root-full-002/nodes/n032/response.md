

```python
"""
Recency-anchored blend (80/20) for weekly Illinois influenza hospital admissions.

Mechanism:
1. Read task.json for target_end_date and history.csv for observations.
2. Compute analogue_date = target_end_date - 365 days.
3. Find the closest row within 42 days of analogue_date; call its value A.
   Fallback if no row within 42 days: A = last observation value.
4. Compute target_lag = (target_end_date - last_obs_date).days.
5. If target_lag <= 30: prediction = 0.8 * last_obs + 0.2 * A.
6. If target_lag > 30: prediction = A (pure seasonal naive).
7. Clamp to max(0, prediction); ensure finite.
8. Write to ./working/prediction.json.

Rationale: The persistence baseline (last observation, MAE 275.23) outperformed
the parent's 50/50 blend with recent 4-week mean (MAE 342.96), indicating the
analogue receives too much weight at short horizons. Shifting to 80% last
observation + 20% analogue should reduce MAE on the 28 short-lag origins while
preserving long-lag behavior (where the analogue is used alone).

Deviations from parent: The parent used 0.5 * A + 0.5 * mean(last 4 obs). This
implementation uses 0.8 * last_obs (single most recent value) + 0.2 * A, giving
dominant weight to the most recent observation while retaining a small seasonal
correction.
"""

import json
import os

import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    last_obs = float(df["admissions"].iloc[-1])
    last_obs_date = df["date"].iloc[-1]

    # Step 2-3: Compute analogue
    analogue_date = target_end_date - pd.Timedelta(days=365)
    date_diffs = (df["date"] - analogue_date).abs()
    idx = date_diffs.idxmin()
    min_diff_days = date_diffs.iloc[idx].days

    if min_diff_days <= 42:
        A = float(df["admissions"].iloc[idx])
    else:
        # Fallback: use last observation if no adequate analogue exists
        A = last_obs

    # Step 4: Compute target lag in days
    target_lag = (target_end_date - last_obs_date).days

    # Step 5-6: Blend or use pure analogue based on lag
    if target_lag <= 30:
        prediction = 0.8 * last_obs + 0.2 * A
    else:
        prediction = A

    # Step 7: Clamp to nonnegative and ensure finite
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = 0.0

    # Step 8: Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```