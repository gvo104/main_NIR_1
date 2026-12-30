

```python
"""
Damped 80/20 seasonal blend for short-lag origins in weekly Illinois influenza hospital admissions.

Mechanism:
  - When the last observation is recent (gap_days <= 28), use a damped seasonal blend:
    prediction = 0.8 * y_last + 0.2 * seasonal_ratio
    where seasonal_ratio = y_target_prior * y_last / y_last_prior.
    y_target_prior is the admissions value 52 weeks before target_end_date,
    and y_last_prior is the admissions value 52 weeks before d_last.
    The 80/20 blend limits the impact of ratio errors while retaining
    directional seasonal information.
  - When the last observation is stale (gap_days > 28), average over a ±14-day window
    centered on the prior-year target date (target_end_date - 364 days).

  Fallbacks:
  - If y_last_prior is zero or missing in the short-gap branch, fall back to y_last.
  - If no prior-year weeks found in the ±14-day window (long gap), fall back to y_last.
  - If history is empty or result is nonfinite/negative, output 0.

Deviation from parent: The parent used the full seasonal ratio for short-lag origins.
This version damps the ratio to 20% weight, blending with 80% persistence (y_last),
to reduce the maximum damage from ratio errors while retaining a small seasonal benefit.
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
        if target_date in date_map:
            return float(date_map[target_date])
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
    y_target_prior = find_value(t_364)

    # Compute d_last - 364 (52 weeks before last observation)
    dlast_364 = d_last - pd.Timedelta(days=364)
    y_last_prior = find_value(dlast_364)

    # Apply the lag-gated logic
    if gap_days <= 28:
        # Short gap: use damped 80/20 seasonal blend
        if y_target_prior is not None and y_last_prior is not None and y_last_prior > 0:
            seasonal_ratio = y_target_prior * y_last / y_last_prior
            prediction = 0.8 * y_last + 0.2 * seasonal_ratio
        else:
            # Fallback: no valid seasonal ratio, use persistence
            prediction = y_last
    else:
        # Long gap: average over ±14-day window around t_364
        window_start = t_364 - pd.Timedelta(days=14)
        window_end = t_364 + pd.Timedelta(days=14)
        window_values = []
        for d in dates:
            if window_start <= d <= window_end:
                window_values.append(float(date_map[d]))

        if window_values:
            prediction = float(np.mean(window_values))
        else:
            # No prior-year weeks in window; fall back to y_last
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