```python
"""
Multi-year 52-week seasonal analog for long-lag origins.

Mechanism:
1. Read history.csv and task.json. Filter date <= issue_date, sort by date.
2. If empty, prediction = 0.
3. Compute gap_days = (target_end_date - last_obs_date).days.
4. If gap_days <= 28: prediction = last observation value (persistence).
5. If gap_days > 28: multi-year 52-week seasonal analog.
   For y = 1, 2, 3 (while target_end_date - 364*y >= first_date):
     candidate = target_end_date - 364*y
     Add all rows with |date - candidate| <= 14 to pool, weight = 0.5**(y-1)
   If pool empty, repeat with <= 28.
   If still empty, fallback to overall median.
   prediction = sum(weight * admissions) / sum(weights) if sum(weights) > 0, else median.
6. Clamp to [0, inf). Write {"prediction": value} to ./working/prediction.json.

Applicability:
- Short-lag (gap <= 28): persistence is optimal as the last observation is fresh.
- Long-lag (gap > 28): recent data is stale (up to 203 days). The parent used only
  a single prior-year ±14 window, which is noisy and target-specific. This version
  pools observations from multiple seasonal cycles (up to 3 years back), weighted
  geometrically toward the most recent year (0.5^(y-1)), reducing variance while
  preserving recency bias and making each target date produce a distinct forecast.

Deviation from parent: The parent uses only target_end_date - 364 (single year) with
a ±14 day window. This version extends to up to 3 years of 52-week-offset matches,
weighted by 0.5^(y-1), providing a more robust seasonal estimate for long-lag origins.

Check trace (control input):
- target_end_date = 2024-11-16, last_obs_date = 2024-04-27, gap = 203 > 28
- y=1: candidate = 2024-11-16 - 364 = 2023-11-18, weight=1.0
  - 2023-11-18 is in history with admissions=360, |0| <= 14, enters pool.
- y=2: candidate = 2024-11-16 - 728 ≈ 2022-11-19, weight=0.5
  - 2022-11-19 >= first_date (2022-10-01), search ±14 days for matching rows.
- y=3: candidate ≈ 2021-11-19 < first_date, stop.
- Pool is non-empty, prediction = weighted mean (not overall median). ✓
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read and sort history, filter by issue_date
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df[df["date"] <= issue_date].sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        first_date = df["date"].iloc[0]
        gap_days = (target_end_date - last_obs_date).days

        if gap_days <= 28:
            # Short-lag: pure persistence
            prediction = float(df["admissions"].iloc[-1])
        else:
            # Long-lag: multi-year 52-week seasonal analog
            pool_admissions = []
            pool_weights = []

            # Primary: ±14 day windows
            for y in range(1, 4):
                candidate = target_end_date - pd.Timedelta(days=364 * y)
                if candidate < first_date:
                    break
                diff = (df["date"] - candidate).abs()
                mask = diff <= pd.Timedelta(days=14)
                if mask.any():
                    idx = df.index[mask]
                    pool_admissions.extend(df.loc[idx, "admissions"].tolist())
                    pool_weights.extend([0.5 ** (y - 1)] * len(idx))

            # Fallback 1: widen to ±28 days
            if not pool_admissions:
                for y in range(1, 4):
                    candidate = target_end_date - pd.Timedelta(days=364 * y)
                    if candidate < first_date:
                        break
                    diff = (df["date"] - candidate).abs()
                    mask = diff <= pd.Timedelta(days=28)
                    if mask.any():
                        idx = df.index[mask]
                        pool_admissions.extend(df.loc[idx, "admissions"].tolist())
                        pool_weights.extend([0.5 ** (y - 1)] * len(idx))

            if pool_admissions:
                w = np.array(pool_weights, dtype=float)
                a = np.array(pool_admissions, dtype=float)
                wsum = w.sum()
                if wsum > 0:
                    prediction = float(np.sum(w * a) / wsum)
                else:
                    prediction = float(np.median(a))
            else:
                # Fallback 2: overall median
                med = df["admissions"].median()
                if np.isnan(med):
                    prediction = 0.0
                else:
                    prediction = float(med)

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```