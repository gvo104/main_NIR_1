

```python
"""
Multi-year same-week median for long gaps in Florida flu admissions forecasting.

Mechanism:
- Read task.json for target_end_date and issue_date.
- Read history.csv, parse dates, sort, keep rows with date <= issue_date and
  finite nonnegative admissions.
- If no valid rows remain, prediction = 0.
- Compute gap = (target_end_date - last_date).days.
- If gap <= 90: use persistence (last observed value).
- If gap > 90: build a seasonal candidate set by looking at anchors
  target_end_date - 364*k days for k=1..4, and collecting all observations
  within ±7 days (inclusive) of each anchor. If any candidates exist,
  prediction = median of candidates; otherwise fall back to persistence.
- Final safety: if prediction is not finite or negative, set to 0.

Rationale:
- When the last released observation lags the target by more than 90 days,
  the target is in a different seasonal phase. A median across prior-year
  same-week observations provides a more robust seasonal level than a single
  annual analogue or raw persistence.
- Short-lag origins (gap <= 90) retain the proven persistence behavior.

Deviations from parent:
- Added the seasonal-branch for long gaps (gap > 90 days) using a multi-year
  same-week median, replacing the parent's uniform persistence for all lags.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = pd.Timestamp(task["issue_date"])

    # Read and filter history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Keep only rows with date <= issue_date and finite nonnegative admissions
    df = df[df["date"] <= issue_date].copy()
    df = df[df["admissions"].notna()].copy()
    df = df[np.isfinite(df["admissions"])].copy()
    df = df[df["admissions"] >= 0].copy()
    df = df.reset_index(drop=True)

    n_rows = len(df)

    if n_rows == 0:
        prediction = 0.0
    else:
        last_val = float(df["admissions"].iloc[-1])
        last_date = df["date"].iloc[-1]
        gap = (target_end_date - last_date).days

        if gap > 90:
            # Build seasonal candidate set from prior years
            candidates = []
            for k in range(1, 5):
                anchor = target_end_date - pd.Timedelta(days=364 * k)
                lower = anchor - pd.Timedelta(days=7)
                upper = anchor + pd.Timedelta(days=7)
                mask = (df["date"] >= lower) & (df["date"] <= upper)
                candidates.extend(df.loc[mask, "admissions"].tolist())

            if len(candidates) > 0:
                prediction = float(np.median(candidates))
            else:
                prediction = last_val
        else:
            # Short gap: use persistence
            prediction = last_val

    # Safety: ensure prediction is finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```