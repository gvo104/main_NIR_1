

```python
"""
Recency-weighted average of last 3 observations for short-lag forecasting of
weekly California influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv. Parse dates, sort by date.
2. Retain only rows with date <= min(issue_date, target_end_date) to ensure
   no future or unreleased observations are used.
3. If no rows remain, write 0.0.
4. Compute lag_days = (target_end_date - last_date).days.
5. If lag_days <= 28: take the last 3 retained observations (or fewer if
   available). Compute weighted average with weights [1, 2, 3] (oldest to
   newest): pred = (1*v[-3] + 2*v[-2] + 3*v[-1]) / 6. If only 2 values,
   pred = (1*v[-2] + 2*v[-1]) / 3. If only 1 value, pred = v[-1].
6. If lag_days > 28: compute target_ly = target_end_date - 364 days. Find
   the retained observation whose date is closest to target_ly and use its
   admission value as the forecast.
7. Clamp to nonnegative finite; write prediction.

Applicability: The short-lag branch smooths single-week stochastic noise by
blending the last 3 observations with recency weights, remaining responsive
to the current season level. The long-lag branch uses a single closest
observation to target_ly as a seasonal anchor.

Deviation: None from the stated plan. The parent's pure persistence in the
short-lag branch is replaced by a recency-weighted average of the last 3
observations, as specified by direction n035-d000.
"""

import json
import os

import numpy as np
import pandas as pd


def write_prediction(pred):
    """Write the forecast to the required output file."""
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": pred}, f)


def main():
    # --- Read inputs ---
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # --- Filter: retain only rows with date <= min(issue_date, target_end_date) ---
    cutoff = min(issue_date, target_end_date)
    df = df[df["date"] <= cutoff].reset_index(drop=True)

    # --- Edge case: no rows remain ---
    if len(df) == 0:
        write_prediction(0.0)
        return

    # --- Compute lag_days ---
    last_date = df["date"].iloc[-1]
    lag_days = (target_end_date - last_date).days

    if lag_days <= 28:
        # Short-lag branch: recency-weighted average of last up to 3 observations
        n = min(3, len(df))
        recent = df["admissions"].iloc[-n:].values.astype(float)

        if n == 3:
            pred = (1.0 * recent[0] + 2.0 * recent[1] + 3.0 * recent[2]) / 6.0
        elif n == 2:
            pred = (1.0 * recent[0] + 2.0 * recent[1]) / 3.0
        else:
            pred = recent[0]
    else:
        # Long-lag branch: find the single observation closest to target_ly
        target_ly = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - target_ly).abs()
        idx = diffs.idxmin()
        pred = float(df["admissions"].iloc[idx])

    # --- Ensure finite and nonnegative ---
    pred = float(pred)
    if not np.isfinite(pred):
        pred = 0.0
    pred = max(0.0, pred)

    write_prediction(pred)


if __name__ == "__main__":
    main()
```