

```python
#!/usr/bin/env python3
"""
Recent-anchored 52-week seasonal multiplier for weekly Texas influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv.
2. Sort by date, filter to rows with date <= issue_date.
3. Let recent_date and recent be the last row.
4. Find A at target_end_date - 364 days (52-week analogue of target).
5. Find R at recent_date - 364 days (52-week counterpart of recent observation).
6. Matching: prefer exact date, then nearest within 7 days, then within 14 days;
   break ties by earliest date.
7. If A is missing, prediction = recent.
8. If A is available and R is missing or <= 0, try R2 at target_end_date - 378 days.
9. If A and R (or R2) are finite positive, prediction = recent * A / R.
10. Otherwise prediction = A.
11. Clamp to finite nonnegative.

Applicability: The multiplier A/R captures the seasonal transition from the
recent observation's position in last year's cycle to the target's position
in last year's cycle. For 14-day-lag origins, R falls at target_end_date - 378,
matching the parent's fixed offset. For longer lags, R adapts to the actual
recent date, producing a seasonally appropriate multiplier rather than a fixed
one. This makes stale-data forecasts vary with the seasonal transition instead
of collapsing to the recent level.

Material deviation: None. Implementation follows the planner instructions exactly.
"""

import json
import math
import os
from datetime import datetime, timedelta

import pandas as pd


def find_value_at_date(df, target_date, max_diff_days=14):
    """
    Find the admissions value at target_date.
    Priority: exact match > nearest within 7 days > nearest within 14 days.
    Break ties by earliest date.
    """
    if len(df) == 0:
        return None

    target_ts = pd.Timestamp(target_date)

    # Exact match
    exact = df[df["date"] == target_ts]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"])

    date_diff = (df["date"] - target_ts).dt.days.abs()

    # Within 7 days
    mask7 = date_diff <= 7
    if mask7.any():
        min_diff = date_diff[mask7].min()
        candidates = df.loc[date_diff[mask7] == min_diff]
        # Break ties by earliest date
        candidates = candidates.sort_values("date")
        return float(candidates.iloc[0]["admissions"])

    # Within 14 days
    mask14 = date_diff <= max_diff_days
    if mask14.any():
        min_diff = date_diff[mask14].min()
        candidates = df.loc[date_diff[mask14] == min_diff]
        # Break ties by earliest date
        candidates = candidates.sort_values("date")
        return float(candidates.iloc[0]["admissions"])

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
        # Get the most recent observation
        recent_date = df.iloc[-1]["date"]
        recent = float(df.iloc[-1]["admissions"])

        # Compute target dates
        a_date = pd.Timestamp(target_end_date - timedelta(days=364))
        r_date = pd.Timestamp(recent_date - timedelta(days=364))

        # Find A (52-week analogue of target)
        A = find_value_at_date(df, a_date, max_diff_days=14)

        if A is None:
            # A is missing, use recent
            prediction = recent
        else:
            # Find R (52-week counterpart of recent)
            R = find_value_at_date(df, r_date, max_diff_days=14)

            if R is not None and R > 0:
                prediction = recent * A / R
            else:
                # R is missing or <= 0, try R2 at target_end_date - 378
                r2_date = pd.Timestamp(target_end_date - timedelta(days=378))
                R2 = find_value_at_date(df, r2_date, max_diff_days=14)

                if R2 is not None and R2 > 0:
                    prediction = recent * A / R2
                else:
                    prediction = A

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