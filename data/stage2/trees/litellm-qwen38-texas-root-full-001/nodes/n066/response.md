

```python
#!/usr/bin/env python3
"""
Single-ratio seasonal forecast with most recent observation for weekly Texas influenza hospital admissions.

Mechanism:
1. Compute d0 = target_end_date - 364 days (52-week analogue date).
2. Find val_d0 = admissions at d0 (exact or nearest within 14 days).
   Find val_d0_14 = admissions at d0 - 14 days (exact or nearest within 14 days).
3. If both values are available and val_d0_14 > 0:
   ratio = val_d0 / val_d0_14
   prediction = most_recent_admissions * ratio
4. Fallback if ratio unavailable:
   - If val_d0 is not None: prediction = val_d0
   - Otherwise: prediction = mean of last 3 observations
5. Clamp to nonnegative finite.

Applicability: Best when the most recent observation is highly informative (e.g., 14-day lag origins
where the last observation is only 2 weeks before target). The 14-day offset for the ratio denominator
captures the immediate pre-peak seasonal slope more accurately than the 28-day offset, recovering the
improvement seen in ancestor n006 (MAE 335.90) over the parent's 28-day offset (MAE 378.14).

Material deviation: None. The implementation follows the planner instructions exactly, changing only
the offset from 28 days to 14 days for the ratio denominator.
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
        d0_14 = pd.Timestamp(d0 - timedelta(days=14))

        # Find values at d0 and d0 - 14
        val_d0 = find_value_at_date(df, d0, max_diff_days=14)
        val_d0_14 = find_value_at_date(df, d0_14, max_diff_days=14)

        # Most recent observation
        most_recent = float(df["admissions"].iloc[-1])

        # Primary mechanism: single ratio scaled by most recent observation
        if val_d0 is not None and val_d0_14 is not None and val_d0_14 > 0:
            ratio = val_d0 / val_d0_14
            prediction = most_recent * ratio
        else:
            # Fallback: use direct analogue
            if val_d0 is not None:
                prediction = val_d0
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