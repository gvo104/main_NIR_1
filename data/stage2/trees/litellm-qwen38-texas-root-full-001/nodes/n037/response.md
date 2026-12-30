

```python
#!/usr/bin/env python3
"""
Ratio-Scaled 52-Week Analogue for weekly Texas influenza hospital admissions.

Mechanism: The primary signal is the 52-week seasonal analogue (last year's value
at the same point in the season). To account for year-to-year intensity changes,
we scale the analogue by the ratio of the most recent observation to its own
52-week analogue. When the current season is running stronger (or weaker) than
last year at a comparable point, the forecast is adjusted proportionally.

Steps:
1. Read task.json and history.csv; filter to dates <= issue_date.
2. Compute d0 = target_end_date - 364 days. Find A: the admissions value at d0
   (exact match), or nearest within ±7 days. If neither found, fall back to mean
   of last min(4, len(df)) values.
3. Iterate observations from most recent to oldest. For each observation (date r,
   value R): compute r_analogue = r - 364 days. If a row exists at r_analogue
   (exact or within ±7 days) with value R_a > 0, set ratio = R / R_a and break.
4. If a valid ratio is found, prediction = ratio * A.
5. If no valid ratio found, prediction = A.
6. If df is empty, prediction = 0.
7. Clamp: if not finite or negative, set to 0.
8. Write to ./working/prediction.json.

Applicability: Best when the history contains observations from both the current
season and the prior season at comparable points. The ratio captures the relative
intensity of the current season versus last year, providing a data-driven scaling
factor that adapts to year-to-year flu season variation.

Material deviation: For the analogue lookup in step 3, a ±7-day tolerance is used
(in addition to exact match) to handle potential gaps in the data, consistent with
the tolerance used in step 2 for finding A.
"""

import json
import math
import os
from datetime import datetime, timedelta

import pandas as pd


def find_value_at_date(df, target_date, tol_days=7):
    """Find the admissions value at target_date (exact or within tol_days)."""
    # Try exact match first
    mask_exact = df["date"] == target_date
    if mask_exact.any():
        return float(df.loc[mask_exact, "admissions"].iloc[0])

    # Try within tolerance
    date_diff = (df["date"] - target_date).dt.days.abs()
    mask_tol = date_diff <= tol_days
    if mask_tol.any():
        # Find the closest one
        closest_idx = date_diff[mask_tol].idxmin()
        return float(df.loc[closest_idx, "admissions"])

    return None


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")
    issue_date = datetime.strptime(task["issue_date"], "%Y-%m-%d")

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Defensive filter: only use rows on or before issue_date
    df = df[df["date"] <= pd.Timestamp(issue_date)].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        # Step 2: Compute d0 and find A (the 52-week analogue value)
        d0 = pd.Timestamp(target_end_date - timedelta(days=364))
        A = find_value_at_date(df, d0, tol_days=7)

        if A is None:
            # Fallback: mean of last min(4, len(df)) values
            last_n = min(4, len(df))
            A = float(df["admissions"].tail(last_n).mean())

        # Steps 3-5: Find ratio from most recent observation with valid analogue
        ratio = None
        # Iterate from most recent to oldest
        for i in range(len(df) - 1, -1, -1):
            r_date = df.loc[i, "date"]
            R = float(df.loc[i, "admissions"])
            r_analogue = r_date - pd.Timedelta(days=364)
            R_a = find_value_at_date(df, r_analogue, tol_days=7)
            if R_a is not None and R_a > 0:
                ratio = R / R_a
                break

        if ratio is not None:
            prediction = ratio * A
        else:
            prediction = A

    # Step 7: Clamp to finite nonnegative
    if not math.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Step 8: Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```