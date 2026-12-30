

```python
"""
Analogue blended with recent seasonal level for weekly Illinois influenza hospital admissions.

Mechanism:
1. Compute analogue_date = target_end_date - 365 days.
2. Find the closest row within 42 days of analogue_date; call its value A.
   Fallback if no row within 42 days: A = last observation value.
3. Compute recent_level = mean of the last min(4, n) admissions values.
4. Compute target_lag = (target_end_date - last_obs_date).days.
5. If target_lag <= 30: prediction = 0.5 * A + 0.5 * recent_level.
6. If target_lag > 30: prediction = A (pure seasonal naive).
7. Clamp to max(0, prediction); ensure finite.
8. Write to ./working/prediction.json.

Rationale: For short-lag origins, recent observations carry information about the
current season's trajectory that the raw analogue discards. Blending the analogue
with the mean of the last 4 observations at 50/50 weight reduces prediction variance
by anchoring to both the seasonal position and the current level. For long-lag origins,
the raw analogue is retained since no recent same-season data exists.

Deviations from parent: The parent used pure seasonal naive (analogue only). This
implementation adds a 50/50 blend with the recent 4-week mean when the target is
within 30 days of the last observation, capturing the current season's level.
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

    # Step 1-2: Compute analogue
    analogue_date = target_end_date - pd.Timedelta(days=365)
    date_diffs = (df["date"] - analogue_date).abs()
    idx = date_diffs.idxmin()
    min_diff_days = date_diffs.iloc[idx].days

    if min_diff_days <= 42:
        A = float(df["admissions"].iloc[idx])
    else:
        # Fallback: use last observation if no adequate analogue exists
        A = float(df["admissions"].iloc[-1])

    # Step 3: Compute recent level (mean of last min(4, n) observations)
    k = min(4, n)
    recent_level = float(df["admissions"].iloc[-k:].mean())

    # Step 4: Compute target lag in days
    last_obs_date = df["date"].iloc[-1]
    target_lag = (target_end_date - last_obs_date).days

    # Step 5-6: Blend or use pure analogue based on lag
    if target_lag <= 30:
        prediction = 0.5 * A + 0.5 * recent_level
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