

```python
"""
Gated seasonal blend for short gaps in Florida influenza hospital admissions.

Mechanism:
- For short gaps (<= 14 days between last observation and target_end_date),
  check if the last observation materially disagrees with the prior-year
  same-week value (anchor = target_end_date - 364 days). If it does
  (last_val < 0.75*ref or last_val > 1.25*ref), blend: 0.7*last_val + 0.3*ref.
  Otherwise, use pure persistence (last_val).
- For long gaps (> 14 days), use pure persistence.

Applicability:
- Designed to correct persistence during seasonal onset/decay when the last
  observation is a transitional value but the prior-year same week is
  available and materially different.

Deviations from parent:
- Added a gated seasonal blend for short-lag cases where the prior-year
  same-week reference disagrees with the last observation.
- Parent used pure persistence for all cases.

Fallbacks:
- No valid rows -> 0.
- Missing seasonal reference or ref = 0 -> persistence (last_val).
- Non-finite or negative prediction -> 0.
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

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter: keep rows with date <= issue_date and finite nonnegative admissions
    df = df[df["date"] <= issue_date]
    df = df[np.isfinite(df["admissions"]) & (df["admissions"] >= 0)]
    df = df.reset_index(drop=True)

    n_rows = len(df)

    if n_rows == 0:
        prediction = 0.0
    else:
        last_val = float(df["admissions"].iloc[-1])
        last_date = df["date"].iloc[-1]
        gap = (target_end_date - last_date).days

        if gap <= 14:
            # Find seasonal reference at anchor = target_end_date - 364 days
            anchor = target_end_date - pd.Timedelta(days=364)

            # Look for exact match first
            ref_val = None
            exact_match = df[df["date"] == anchor]
            if len(exact_match) > 0:
                ref_val = float(exact_match["admissions"].iloc[0])
            else:
                # Find nearest row within 7 days of anchor
                diffs = (df["date"] - anchor).dt.days.abs()
                within_7 = diffs <= 7
                if within_7.any():
                    candidates = df[within_7]
                    candidate_diffs = (candidates["date"] - anchor).dt.days.abs()
                    min_diff = candidate_diffs.min()
                    # On ties, choose earlier date
                    tied = candidates[candidate_diffs == min_diff]
                    ref_val = float(tied.sort_values("date")["admissions"].iloc[0])

            # Apply gated blend
            if ref_val is not None and ref_val > 0:
                if last_val < 0.75 * ref_val or last_val > 1.25 * ref_val:
                    prediction = 0.7 * last_val + 0.3 * ref_val
                else:
                    prediction = last_val
            else:
                prediction = last_val
        else:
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