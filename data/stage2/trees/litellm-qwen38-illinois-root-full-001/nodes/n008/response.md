

```python
"""
52-week seasonal ratio forecast for weekly Illinois influenza hospital admissions.

Mechanism: Uses the value from the same week last year (target_end_date - 364 days)
as the base seasonal estimate, scaled by the ratio of the current last observation
to its own 52-week counterpart. This captures both the seasonal pattern and the
current intensity level.

Formula:
  Let t = target_end_date, d_last = last observation date, y_last = admissions[d_last]
  y_t364 = admissions at t-364 (nearest within 3 days if exact missing)
  y_dlast364 = admissions at d_last-364 (nearest within 3 days if exact missing)

  If y_t364 exists:
    If y_dlast364 exists and > 0: pred = y_t364 * y_last / y_dlast364
    Else: pred = y_t364
  Else:
    pred = y_last (or 0 if no history)

Applicability: Best when last year's data is available in the history and the
season is building (short-lag origins) or when the stale spring observation is
repeated across long-lag targets. Falls back to last observation when no
seasonal counterpart exists.

Deviation from parent: Replaces the naive last-observation baseline with a
seasonal ratio that leverages the strong annual periodicity of flu admissions.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task.json
    task_path = "./input/task.json"
    with open(task_path, "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    history_path = "./input/history.csv"
    df = pd.read_csv(history_path, parse_dates=["date"])

    # Handle edge case: empty history
    if len(df) == 0:
        prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Sort by date and filter to observations published by issue_date
    df = df.sort_values("date").reset_index(drop=True)
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Build date-to-admissions map and list of dates
    date_map = dict(zip(df["date"], df["admissions"]))
    dates = df["date"].tolist()

    # Get last observation
    d_last = df["date"].iloc[-1]
    y_last = float(df["admissions"].iloc[-1])

    # Function to find value at a target date with 3-day tolerance
    def find_value(target_date, tol_days=3):
        """Find admissions value at target_date, allowing up to tol_days drift."""
        # Exact match first
        if target_date in date_map:
            return float(date_map[target_date])
        # Nearest within tolerance
        best_date = None
        best_diff = tol_days + 1
        for d in dates:
            diff = abs((d - target_date).days)
            if diff < best_diff:
                best_diff = diff
                best_date = d
        if best_date is not None and best_diff <= tol_days:
            return float(date_map[best_date])
        return None

    # Compute t - 364 (52 weeks before target)
    t_364 = target_end_date - pd.Timedelta(days=364)
    y_t364 = find_value(t_364)

    # Compute d_last - 364 (52 weeks before last observation)
    dlast_364 = d_last - pd.Timedelta(days=364)
    y_dlast364 = find_value(dlast_364)

    # Apply the seasonal ratio logic
    if y_t364 is not None:
        if y_dlast364 is not None and y_dlast364 > 0:
            prediction = y_t364 * y_last / y_dlast364
        else:
            # y_dlast364 is 0 or missing; use seasonal value unscaled
            prediction = y_t364
    else:
        # No seasonal counterpart for target; fall back to last observation
        prediction = y_last

    # Ensure prediction is finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```