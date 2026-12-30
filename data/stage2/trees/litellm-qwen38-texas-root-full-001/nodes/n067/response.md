

```python
#!/usr/bin/env python3
"""
Seasonal forecast with long-lag guard for weekly Texas influenza hospital admissions.

Mechanism:
1. Compute d0 = target_end_date - 364 days (52-week analogue date).
2. Find val_d0 = admissions at d0 (exact or nearest within 14 days).
3. Compute gap_days = (target_end_date - last_observation_date).days.
4. If gap_days > 56 and val_d0 is not None:
   - The most recent observation comes from a different flu season (spring/summer low).
   - Multiplying by a ratio would produce a systematically biased forecast.
   - Use val_d0 directly as the prediction (the 52-week analogue is the best available estimate).
5. If gap_days <= 56 (recent observations are informative):
   - Find val_d0_28 = admissions at d0 - 28 days (exact or nearest within 14 days).
   - If both val_d0 and val_d0_28 available and val_d0_28 > 0:
     ratio = val_d0 / val_d0_28
     prediction = most_recent_admissions * ratio
   - Else if val_d0 is not None: prediction = val_d0
   - Else: prediction = mean of last 3 observations
6. Clamp to nonnegative finite.

Applicability: The long-lag guard (gap_days > 56) handles origins where the last
published observation is 2+ months before the target, meaning it belongs to a
different seasonal regime. In such cases the direct 52-week analogue is far more
representative than a ratio-scaled recent value. For short-lag origins (gap <= 56),
the ratio mechanism leverages the informative recent observation.

Material deviation: None. The implementation follows the planner instructions exactly.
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
        d0_28 = pd.Timestamp(d0 - timedelta(days=28))

        # Find values at d0 and d0 - 28
        val_d0 = find_value_at_date(df, d0, max_diff_days=14)
        val_d0_28 = find_value_at_date(df, d0_28, max_diff_days=14)

        # Most recent observation
        most_recent = float(df["admissions"].iloc[-1])

        # Compute gap between last observation and target
        last_date = df["date"].iloc[-1]
        gap_days = (pd.Timestamp(target_end_date) - last_date).days

        # Long-lag guard: if gap > 56 days, use direct 52-week analogue
        if gap_days > 56 and val_d0 is not None:
            prediction = val_d0
        else:
            # Short-lag: use ratio mechanism
            if val_d0 is not None and val_d0_28 is not None and val_d0_28 > 0:
                ratio = val_d0 / val_d0_28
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