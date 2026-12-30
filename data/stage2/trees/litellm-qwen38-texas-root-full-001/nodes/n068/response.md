

```python
#!/usr/bin/env python3
"""
Spring-intensity-adjusted 52-week analogue for long-lag origins in weekly Texas influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv. Filter rows to date <= issue_date, sort by date.
2. Compute lag_days = (target_end_date - last_observed_date).days.
3. If lag_days > 100 (long-lag regime):
   - d0 = target_end_date - 364 days; base = find_value_at_date(d0, 14 days).
   - If base is missing: prediction = mean of last 3 admissions (or 0 if none).
   - Otherwise: now = last observed admissions; prior_date = last_observed_date - 364 days;
     prior = find_value_at_date(prior_date, 14 days).
   - If prior is missing, prior <= 0, or now/prior is nonfinite: prediction = base.
   - Otherwise: ratio = now / prior, clip to [0.25, 4.0], prediction = base * clipped_ratio.
4. If lag_days <= 100 (short-lag regime):
   - Same as parent: single-ratio approach with d0 and d0-28.
5. Clamp to nonnegative finite. Write to ./working/prediction.json.

Applicability: In the long-lag regime, the latest spring level relative to last year's same
spring week indicates whether the current season is running stronger or weaker. Scaling the
52-week fall analogue by this clipped ratio should reduce MAE when the spring deviation
persists into fall, while the direct-analogue fallback preserves safety.

Material deviation: None. Implements the planner direction exactly.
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
            # Long-lag regime: spring-intensity-adjusted 52-week analogue
            base = find_value_at_date(df, d0, max_diff_days=14)
            if base is None:
                # Fallback: mean of last 3 observations
                last_n = min(3, len(df))
                prediction = float(df["admissions"].tail(last_n).mean())
            else:
                # Get the latest observed week's value
                now = float(df["admissions"].iloc[-1])
                # Find last year's same spring week
                prior_date = last_observed_date - pd.Timedelta(days=364)
                prior = find_value_at_date(df, prior_date, max_diff_days=14)

                if prior is None or prior <= 0 or not math.isfinite(now / prior):
                    prediction = base
                else:
                    ratio = now / prior
                    clipped_ratio = max(0.25, min(4.0, ratio))
                    prediction = base * clipped_ratio
        else:
            # Short-lag regime: use single-ratio approach (parent behavior)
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