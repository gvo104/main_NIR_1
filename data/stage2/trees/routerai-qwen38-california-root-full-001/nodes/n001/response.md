```python
"""
Same-week prior-year analogue forecast for weekly CA influenza hospital admissions.

Mechanism: Compute candidate date = target_end_date - 364 days. Find the
observation nearest to that candidate date (within 7 days). If found, output
its admissions value (ties broken toward the later date). Fallback: median
of observations within 28 days of candidate, else overall median, else 0.

Applicability: Works for both short-lag and long-lag regimes. For long-lag
origins where recent data are stale (e.g., spring data when target is winter),
the prior-year same-week analogue provides a seasonally relevant baseline.
For short-lag origins, the prior-year week still serves as a reasonable
seasonal reference.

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

    # Compute candidate date: exactly 364 days before target_end_date
    cand = target_end_date - pd.Timedelta(days=364)

    # Primary: find observation nearest to cand within 7 days
    diff = (df["date"] - cand).abs()
    mask_7 = diff <= pd.Timedelta(days=7)

    if mask_7.any():
        candidates = df[mask_7].copy()
        candidates["dist"] = (candidates["date"] - cand).abs()
        # Sort by distance ascending, then by date descending (ties -> later)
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
            if len(df) > 0:
                prediction = float(df["admissions"].median())
            else:
                prediction = 0.0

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