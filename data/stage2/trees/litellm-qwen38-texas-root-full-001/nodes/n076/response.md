

```python
#!/usr/bin/env python3
"""
Short-gap median seasonal ratio for weekly Texas influenza hospital admissions.

Mechanism: The 52-week seasonal analogue provides the base scale (A), and a
ratio estimated from recent current-season vs prior-season pairs provides the
intensity adjustment. When the gap between the last observation and the target
is short (<=56 days), we use the median of up to four recent ratios for a more
stable estimate than a single latest ratio. When the gap is large (>56 days),
we fall back to the parent's single-latest-ratio approach.

Steps:
1. Read task.json and history.csv; filter to dates <= issue_date, sort ascending.
2. If history is empty, write prediction 0 and stop.
3. Compute A: the 52-week analogue at target_end_date - 364 days (exact match,
   then nearest within 7 days). If none found, A = mean of last min(4, len) values.
4. Compute gap = (target_end_date - latest_date).days.
5. If gap <= 56 (short-gap branch):
   a. Take the last up-to-4 rows.
   b. For each row, find its 52-week prior (date - 364, exact then within 7 days).
   c. Keep pairs where prior > 0; compute ratio = current / prior.
   d. If 3+ ratios: ratio_est = median; if 2: mean; if 1: that ratio; if 0: None.
6. If gap > 56 (long-gap branch):
   a. Scan from latest to oldest; use the first row with a valid positive prior.
   b. ratio_est = that single ratio, or None if none found.
7. prediction = ratio_est * A if ratio_est is not None, else A.
8. Clamp to finite nonnegative. Write to ./working/prediction.json.

Applicability: Best when history spans at least two seasons. The median-of-ratios
approach in the short-gap branch reduces sensitivity to anomalous single weeks
while preserving the seasonal-scale mechanism when only one comparable pair exists.

Material deviation from parent: The parent always uses a single latest ratio.
This implementation uses the median of up to 4 recent ratios when the gap is
short (<=56 days), which is more robust to reporting anomalies in individual
weeks. For long gaps (>56 days), the behavior is identical to the parent.
"""

import json
import math
import os
from datetime import datetime, timedelta

import numpy as np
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
        # Step 3: Compute A (the 52-week analogue value at target_end_date - 364)
        d0 = pd.Timestamp(target_end_date - timedelta(days=364))
        A = find_value_at_date(df, d0, tol_days=7)

        if A is None:
            last_n = min(4, len(df))
            A = float(df["admissions"].tail(last_n).mean())

        # Step 4: Compute gap
        latest_date = df["date"].max()
        gap = (pd.Timestamp(target_end_date) - latest_date).days

        ratio_est = None

        if gap <= 56:
            # Short-gap branch: use median of up to 4 recent ratios
            n_recent = min(4, len(df))
            recent = df.tail(n_recent).reset_index(drop=True)

            ratios = []
            for i in range(len(recent)):
                r_date = recent.loc[i, "date"]
                R = float(recent.loc[i, "admissions"])
                r_analogue = r_date - pd.Timedelta(days=364)
                R_a = find_value_at_date(df, r_analogue, tol_days=7)
                if R_a is not None and R_a > 0:
                    ratios.append(R / R_a)

            if len(ratios) >= 3:
                ratio_est = float(np.median(ratios))
            elif len(ratios) == 2:
                ratio_est = float(np.mean(ratios))
            elif len(ratios) == 1:
                ratio_est = ratios[0]
            else:
                ratio_est = None
        else:
            # Long-gap branch: parent fallback - first valid ratio from latest
            for i in range(len(df) - 1, -1, -1):
                r_date = df.loc[i, "date"]
                R = float(df.loc[i, "admissions"])
                r_analogue = r_date - pd.Timedelta(days=364)
                R_a = find_value_at_date(df, r_analogue, tol_days=7)
                if R_a is not None and R_a > 0:
                    ratio_est = R / R_a
                    break

        # Step 7: Compute prediction
        if ratio_est is not None:
            prediction = ratio_est * A
        else:
            prediction = A

    # Step 8: Clamp to finite nonnegative
    if not math.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```