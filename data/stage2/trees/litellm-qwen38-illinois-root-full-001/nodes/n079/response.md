

```python
"""
Blended persistence and seasonal ratio for short-lag origins: weekly Illinois influenza hospital admissions.

Mechanism:
  - When the last observation is recent (gap_days <= 28), compute a 50/50 blend of
    persistence (y_last) and the uncapped seasonal ratio:
      seasonal_pred = y_target_prior * (y_last / y_last_prior)
      prediction = 0.5 * y_last + 0.5 * seasonal_pred
    where y_target_prior is the admissions value 52 weeks before target_end_date,
    and y_last_prior is the admissions value 52 weeks before d_last.
  - When the last observation is stale (gap_days > 28), the ratio is unreliable.
    Use only the prior-year target-week value (y_target_prior) as an unscaled seasonal anchor.
  - Fallbacks:
    - If y_last_prior is 0 or missing in the short-gap branch:
      prediction = 0.5 * y_last + 0.5 * y_target_prior (if y_target_prior exists), else y_last.
    - If y_target_prior is missing: prediction = y_last.
    - If history is empty or result is nonfinite/negative, output 0.

Applicability: Best for origins where last year's data is available in history.
The 50/50 blend hedges between persistence (which works well on short lags) and
the seasonal ratio (which adds signal when the ratio is stable). This reduces
variance compared to either pure component.

Deviation from parent: Replaced the capped ratio (clip to [0.3, 3.0]) with a 50/50
blend of y_last and the uncapped seasonal ratio. The parent's cap made things worse
(MAE 302.64 vs 283.61 uncapped vs 275.23 persistence), suggesting the ratio's value
is in its central range. The blend effectively shrinks the ratio's contribution,
mimicking a softer cap while preserving the seasonal signal.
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

    # Apply the lag-gated blended persistence + seasonal ratio logic
    if gap_days <= 28:
        # Short gap: use the 50/50 blend
        if y_target_prior is not None:
            if y_last_prior is not None and y_last_prior > 0:
                seasonal_pred = y_target_prior * (y_last / y_last_prior)
                prediction = 0.5 * y_last + 0.5 * seasonal_pred
            else:
                # y_last_prior is 0 or missing; blend with unscaled seasonal
                prediction = 0.5 * y_last + 0.5 * y_target_prior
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