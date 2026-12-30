

```python
#!/usr/bin/env python3
"""
Seasonal Ratio Scaling (no gate) for weekly Texas influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv.
2. Compute d0 = target_end_date - 364 days (52-week analogue date)
   and d1 = target_end_date - 378 days (53-week pre-analogue date).
3. Find analogue = admissions value at d0 (±14 days tolerance) and
   pre_analogue = admissions value at d1 (±14 days tolerance) from history.
4. Get recent = last observation value.
5. ALWAYS apply ratio scaling: prediction = recent * (analogue / pre_analogue).
   This captures week-over-week seasonal momentum from the 52-week cycle
   regardless of the absolute calendar distance between the last observation
   and the target.
6. Fallback if pre_analogue is missing or zero: use direct analogue if available,
   else mean of last 3 observations.
7. Clamp to nonnegative finite.

Applicability: The 52-week ratio (analogue/pre_analogue) represents the expected
seasonal change rate. Multiplying the recent observation by this ratio projects
the current level forward using last year's seasonal dynamics. This works
uniformly whether the last observation is in the same season or a different
season as the target, because the ratio encodes the seasonal transition.

Material deviation: None. Implementation follows the planner instructions exactly.
The only change from the parent is removal of the circular day-of-year distance
gate that previously switched to the direct analogue for cross-season cases.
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
        # Compute the 52-week analogue date (364 days = exactly 52 weeks)
        d0 = pd.Timestamp(target_end_date - timedelta(days=364))
        d1 = pd.Timestamp(target_end_date - timedelta(days=378))

        # Find analogue and pre_analogue
        analogue = find_value_at_date(df, d0, max_diff_days=14)
        pre_analogue = find_value_at_date(df, d1, max_diff_days=14)

        # Get the most recent observation
        recent = float(df.iloc[-1]["admissions"])

        # ALWAYS use ratio scaling (no seasonal distance gate)
        if pre_analogue is not None and pre_analogue > 0 and analogue is not None:
            ratio = analogue / pre_analogue
            prediction = recent * ratio
        else:
            # Fallback: direct analogue
            if analogue is not None:
                prediction = analogue
            else:
                # Mean of last 3 observations
                last_n = min(3, len(df))
                prediction = float(df["admissions"].tail(last_n).mean())

    # Ensure prediction is finite and nonnegative
    if not math.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```