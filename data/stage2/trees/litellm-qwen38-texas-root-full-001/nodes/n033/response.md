

```python
#!/usr/bin/env python3
"""
Lag-aware direct analogue for long-lag origins in weekly Texas influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv. Filter rows to date <= issue_date.
2. Compute lag_days = (target_end_date - last_observed_date).days.
3. If lag_days > 100 (long-lag regime, e.g., spring data for a fall target):
   - Compute d0 = target_end_date - 364 days (52-week analogue date).
   - Find val_d0 (exact or nearest within 14 days).
   - If found, prediction = val_d0 (direct seasonal analogue).
   - Fallback: mean of last 3 observations.
4. If lag_days <= 100 (short-lag regime, recent data is from the same season):
   - Compute d0 = target_end_date - 364 days.
   - Find val_d0 and val_d0_28 (at d0 - 28 days).
   - If both exist and val_d0_28 > 0: prediction = most_recent * (val_d0 / val_d0_28).
   - Fallback: val_d0 if available, else mean of last 3 observations.
5. Clamp to nonnegative finite. Write to ./working/prediction.json.

Applicability: In the long-lag regime (last observation > 100 days before target), the
recent data comes from a completely different season (e.g., spring values for a fall target).
The seasonal ratio mechanism (scaling a spring level by last year's slope) is unreliable
because the slope spans an entire seasonal transition. The direct 52-week analogue value
directly estimates the target season's level from last year's same-calendar-period observation.
In the short-lag regime, the recent data is from the same season as the target, so scaling
by a seasonal ratio is appropriate.

Material deviation: For the short-lag case (lag_days <= 100), this uses a single-ratio
approach (val_d0 / val_d0_28) rather than the parent's multi-point ratio (averaging
ratios at 14, 42, 70-day offsets). This follows the planner direction exactly.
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
        # Compute lag_days: how far the last observation is from the target
        last_observed_date = df["date"].iloc[-1]
        lag_days = (pd.Timestamp(target_end_date) - last_observed_date).days

        # Compute the 52-week analogue date (364 days = exactly 52 weeks)
        d0 = pd.Timestamp(target_end_date - timedelta(days=364))

        if lag_days > 100:
            # Long-lag regime: use direct 52-week analogue
            val_d0 = find_value_at_date(df, d0, max_diff_days=14)
            if val_d0 is not None:
                prediction = val_d0
            else:
                # Fallback: mean of last 3 observations
                last_n = min(3, len(df))
                prediction = float(df["admissions"].tail(last_n).mean())
        else:
            # Short-lag regime: use single-ratio approach
            val_d0 = find_value_at_date(df, d0, max_diff_days=14)
            d0_28 = d0 - pd.Timedelta(days=28)
            val_d0_28 = find_value_at_date(df, d0_28, max_diff_days=14)

            most_recent = float(df["admissions"].iloc[-1])

            if val_d0 is not None and val_d0_28 is not None and val_d0_28 > 0:
                prediction = most_recent * (val_d0 / val_d0_28)
            elif val_d0 is not None:
                prediction = val_d0
            else:
                # Fallback: mean of last 3 observations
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