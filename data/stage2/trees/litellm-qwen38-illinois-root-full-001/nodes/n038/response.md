

```python
"""
Capped seasonal ratio for short-lag origins: weekly Illinois influenza hospital admissions.

Mechanism:
  - When the last observation is recent (gap_days <= 28), use the seasonal ratio:
    prediction = y_target_prior * clip(y_last / y_last_prior, 0.3, 3.0)
    where y_target_prior is the admissions value 52 weeks before target_end_date,
    and y_last_prior is the admissions value 52 weeks before d_last.
    The ratio is capped to [0.3, 3.0] to limit damage from unstable denominators
    when y_last_prior is small (early or late flu season).
  - When the last observation is stale (gap_days > 28), the ratio is unreliable
    because y_last and y_last_prior are from very different seasonal phases.
    In this case, use only the prior-year target-week value (y_target_prior)
    as an unscaled seasonal anchor.

  Fallbacks:
  - If y_target_prior is missing, fall back to y_last.
  - If y_last_prior is zero or missing in the short-gap branch, use y_target_prior unscaled.
  - If history is empty or result is nonfinite/negative, output 0.

Applicability: Best for origins where last year's data is available in history.
The gating at 28 days prevents the hazardous ratio when the last observation
is many weeks old (e.g., spring observation used to predict a fall/winter target).
The cap at [0.3, 3.0] addresses the parent's weakness: when y_last_prior is small
(early/late season), the uncapped ratio can be extreme, producing outsized errors.

Deviation from parent: Added np.clip(ratio, 0.3, 3.0) in the short-lag branch.
The parent (MAE 283.61) was worse than the persistence baseline (MAE 275.23),
indicating the seasonal ratio adds net error. The cap limits the damage from
unstable denominators while preserving the ratio's benefit when it is reasonable.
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

    # Compute gap in days between last observation and target
    gap_days = (target_end_date - d_last).days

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

    # Compute target_end_date - 364 (52 weeks before target)
    t_364 = target_end_date - pd.Timedelta(days=364)
    y_target_prior = find_value(t_364)

    # Compute d_last - 364 (52 weeks before last observation)
    dlast_364 = d_last - pd.Timedelta(days=364)
    y_last_prior = find_value(dlast_364)

    # Apply the lag-gated capped seasonal ratio logic
    if gap_days <= 28:
        # Short gap: use the capped seasonal ratio
        if y_target_prior is not None:
            if y_last_prior is not None and y_last_prior > 0:
                ratio = y_last / y_last_prior
                capped_ratio = float(np.clip(ratio, 0.3, 3.0))
                prediction = y_target_prior * capped_ratio
            else:
                # y_last_prior is 0 or missing; use seasonal value unscaled
                prediction = y_target_prior
        else:
            # No seasonal counterpart for target; fall back to last observation
            prediction = y_last
    else:
        # Long gap: ratio is unreliable, use unscaled prior-year target-week value
        if y_target_prior is not None:
            prediction = y_target_prior
        else:
            # No seasonal counterpart; fall back to last observation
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