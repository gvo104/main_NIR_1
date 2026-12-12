```python
"""
Weighted recent average for short-lag forecast of weekly CA influenza hospital admissions.

Mechanism:
- Compute gap_days = (target_end_date - last_observation_date).days
- If gap_days <= 28: use a weighted average of the last up-to-3 observations
  (most recent first): 0.6*v1 + 0.25*v2 + 0.15*v3.
  If only 2 available: 0.7*v1 + 0.3*v2.
  If only 1 available: v1 (persistence fallback).
  If 0: prediction = 0.
- If gap_days > 28: use prior-year same-week analogue (target_end_date - 364 days),
  finding the nearest observation within 7 days (ties broken toward later date).
  Fallback chain: median within 28 days of candidate, overall median, 0.

Applicability: For short-lag origins (gap <= 28 days), a weighted average of the
last 3 observations smooths week-to-week noise while retaining responsiveness to
the current epidemic level. For long-lag origins (gap > 28 days), recent data is
stale and the prior-year same-week value provides a seasonally relevant baseline.

No material deviation from the planner direction.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_obs_date = df.iloc[-1]["date"]
        last_obs_val = float(df.iloc[-1]["admissions"])
        gap_days = (target_end_date - last_obs_date).days

        if gap_days <= 28:
            # Weighted average of last up-to-3 observations (most recent first)
            n = len(df)
            if n >= 3:
                v1 = float(df.iloc[-1]["admissions"])
                v2 = float(df.iloc[-2]["admissions"])
                v3 = float(df.iloc[-3]["admissions"])
                prediction = 0.6 * v1 + 0.25 * v2 + 0.15 * v3
            elif n == 2:
                v1 = float(df.iloc[-1]["admissions"])
                v2 = float(df.iloc[-2]["admissions"])
                prediction = 0.7 * v1 + 0.3 * v2
            elif n == 1:
                prediction = float(df.iloc[-1]["admissions"])
            else:
                prediction = 0.0
        else:
            # Prior-year analogue
            cand = target_end_date - pd.Timedelta(days=364)

            diff = (df["date"] - cand).abs()
            mask_7 = diff <= pd.Timedelta(days=7)

            if mask_7.any():
                candidates = df[mask_7].copy()
                candidates["dist"] = (candidates["date"] - cand).abs()
                candidates = candidates.sort_values(
                    ["dist", "date"], ascending=[True, False]
                )
                prediction = float(candidates.iloc[0]["admissions"])
            else:
                # Fallback 1: median of rows within 28 days of cand
                mask_28 = (df["date"] - cand).abs() <= pd.Timedelta(days=28)
                if mask_28.any():
                    prediction = float(df.loc[mask_28, "admissions"].median())
                else:
                    # Fallback 2: overall median
                    prediction = float(df["admissions"].median())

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