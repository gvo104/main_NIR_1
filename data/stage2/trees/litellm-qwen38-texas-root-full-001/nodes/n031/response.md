

```python
#!/usr/bin/env python3
"""
Aligned Seasonal Ratio for weekly Texas influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv.
2. Compute d0 = target_end_date - 364 days. Find analogue = value at d0 (±14 days).
3. Compute last_obs_date = date of the last row in history.
4. Compute aligned_ref_date = last_obs_date - 364 days.
5. Find aligned_ref = value at aligned_ref_date (±14 days) from history.
6. Get recent = last observation value.
7. If aligned_ref is not None and aligned_ref > 0 and analogue is not None:
   prediction = recent * (analogue / aligned_ref).
8. Fallback if aligned_ref is missing or zero:
   a. Use pre_analogue (target_end_date - 378 days, ±14 days) as denominator.
   b. If that is also missing or zero: use analogue directly.
   c. If analogue is also missing: mean of last 3 observations.
9. Clamp to nonnegative finite.

Applicability: Unlike the parent which gates on circular day-of-year distance
and falls back to the direct analogue for cross-season origins, this approach
always uses ratio scaling but aligns the denominator to the last observation's
calendar position. For long-lag origins where the last observation is 4-6 months
before the target, the aligned denominator captures the true seasonal trajectory
between the current position and the target, rather than an irrelevant mid-season
week-over-week change. For same-season origins where the last observation is close
to the target, the aligned_ref naturally approaches the analogue value, yielding
a ratio near 1 and a prediction close to the recent observation.

Material deviation: None. Implementation follows the planner instructions exactly.
"""

import json
import math
import os
from datetime import datetime, timedelta

import pandas as pd


def find_value_at_date(df, target_date, max_diff_days=14):
    """Find the admissions value at target_date (exact or nearest within max_diff_days)."""
    exact = df[df["date"] == target_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"])

    date_diff = (df["date"] - target_date).dt.days.abs()
    mask = date_diff <= max_diff_days
    if mask.any():
        min_diff = date_diff[mask].min()
        closest = df.loc[date_diff[mask] == min_diff]
        return float(closest.iloc[0]["admissions"])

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
        # Step 2: Compute d0 = target_end_date - 364 days (52-week analogue)
        d0 = pd.Timestamp(target_end_date - timedelta(days=364))
        analogue = find_value_at_date(df, d0, max_diff_days=14)

        # Step 3: Get last observation
        recent = float(df.iloc[-1]["admissions"])
        last_obs_date = df.iloc[-1]["date"].to_pydatetime()

        # Step 4: Compute aligned_ref_date = last_obs_date - 364 days
        aligned_ref_date = pd.Timestamp(last_obs_date - timedelta(days=364))
        aligned_ref = find_value_at_date(df, aligned_ref_date, max_diff_days=14)

        # Step 7: Main mechanism - aligned seasonal ratio
        if aligned_ref is not None and aligned_ref > 0 and analogue is not None:
            prediction = recent * (analogue / aligned_ref)
        else:
            # Step 8a: Fallback - use pre_analogue (target_end_date - 378 days)
            d1 = pd.Timestamp(target_end_date - timedelta(days=378))
            pre_analogue = find_value_at_date(df, d1, max_diff_days=14)

            if pre_analogue is not None and pre_analogue > 0 and analogue is not None:
                prediction = recent * (analogue / pre_analogue)
            elif analogue is not None:
                # Step 8b: Use analogue directly
                prediction = analogue
            else:
                # Step 8c: Mean of last 3 observations
                last_n = min(3, len(df))
                prediction = float(df["admissions"].tail(last_n).mean())

    # Step 9: Clamp to nonnegative finite
    if not math.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```