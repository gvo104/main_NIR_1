

```python
"""
Long-lag seasonal bridge with current-season offset (n040-d001).

Mechanism:
- Read task.json and history.csv; sort by date and keep only rows <= issue_date.
- If empty, write 0.
- Let last_date/last_val be the final row. gap = (target_end_date - last_date).days.
- Define analog(d) as the row nearest to d - 364 days within 7 days, tie-break earlier date.
- If gap <= 28: use persistence (last observation's admissions value).
- If gap > 28:
  - tp = analog(target_end_date), ap = analog(last_date)
  - If both exist: prediction = tp_admissions + (last_val - ap_admissions)
  - Else if tp exists: prediction = tp_admissions
  - Else: use parent month+week-of-month mean, falling back to overall mean.
- Clip negative to 0, replace nonfinite with most specific available fallback.

Rationale: For origins with large gaps (>28 days), the current season's level change
relative to last year provides a useful adjustment to the prior-year target value.
This captures the fact that the current flu season may be stronger or weaker than
last year, which the parent's unweighted month+week-of-month average discards.
"""

import json
import math
import os
import pandas as pd


def week_of_month(day_of_month):
    """Compute week-of-month as ceil(day_of_month / 7)."""
    return math.ceil(day_of_month / 7)


def find_analog(df, target_date):
    """
    Find the row in df nearest to target_date - 364 days, within 7 days.
    Tie-break: earlier date.
    Returns the admissions value as float, or None if no match found.
    """
    ref_date = target_date - pd.Timedelta(days=364)
    diffs = (df["date"] - ref_date).abs()
    mask = diffs <= pd.Timedelta(days=7)
    candidates = df[mask]
    if candidates.empty:
        return None
    min_diff = diffs[mask].min()
    best = candidates[diffs[mask] == min_diff]
    if len(best) > 1:
        best = best.sort_values("date").iloc[0]
    else:
        best = best.iloc[0]
    return float(best["admissions"])


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])

    # Fallback: if history is empty, output 0.0
    if df.empty:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Sort by date and keep only rows <= issue_date
    df = df.sort_values("date").reset_index(drop=True)
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    # If after filtering, empty
    if df.empty:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Compute gap between last observation and target end date
    last_obs_date = df["date"].iloc[-1]
    last_val = float(df["admissions"].iloc[-1])
    gap = (target_end_date - last_obs_date).days

    if gap <= 28:
        # Persistence: use last observation's admissions value
        prediction = last_val
    else:
        # Long-lag seasonal bridge with current-season offset
        tp_val = find_analog(df, target_end_date)
        ap_val = find_analog(df, last_obs_date)

        if tp_val is not None and ap_val is not None:
            prediction = tp_val + (last_val - ap_val)
        elif tp_val is not None:
            prediction = tp_val
        else:
            # Fallback: parent month+week-of-month mean
            M = target_end_date.month
            W = week_of_month(target_end_date.day)

            df["month"] = df["date"].dt.month
            df["wom"] = df["date"].dt.day.apply(week_of_month)

            matches = df[(df["month"] == M) & (df["wom"] == W)]

            if len(matches) > 0:
                prediction = float(matches["admissions"].mean())
            else:
                prediction = float(df["admissions"].mean())

    # Ensure finite and nonnegative
    if not math.isfinite(prediction):
        prediction = float(df["admissions"].mean())
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```