

```python
"""
Short-lag linear trend extrapolation with bounded YoY fallback.

Mechanism: For each forecast origin, compute the gap between the last available
observation and target_end_date. Branch on gap:
- gap <= 21: Fit a linear regression on the last min(4, len(df)) observations
  (x = [0, 1, ..., n-1], y = corresponding values). Extrapolate one step ahead
  to x = n. Clip result to [0, 3 * last_val]. If fewer than 3 observations,
  fall back to last_val.
- gap > 21: Use the parent's bounded year-over-year ratio prior logic:
  compute ratio of recent current-year values to their previous-year counterparts
  (up to 3 latest paired dates, nearest within 3 days), clip ratio to [0.25, 4],
  scale the previous-year target value. Blend with last observation based on gap
  magnitude (0.7/0.3 for 22-60 days, seasonal directly for >60 days).
  Cap to [0, 4 * max(1, last, prev_target, seasonal)].

Applicability: Designed to improve MAE on short-lag origins (gap <= 21 days)
where a rising or falling flu trend should be extrapolated forward rather than
pulled toward a potentially stale seasonal anchor. The linear trend captures
momentum in the most recent 3-4 weeks of data.

Deviation: None from the planner direction. The control check confirms:
with last 4 values (5, 12, 27, 34), slope ≈ 10.2/week, forecast ≈ 45.0,
which is >= last_val (34) and < 3*last_val (102).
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
    df = df.sort_values("date").reset_index(drop=True)

    # Keep only observations published by issue_date
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    # Handle edge case: empty history
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Build date -> value mapping
    date_to_val = {}
    for _, row in df.iterrows():
        date_to_val[row["date"]] = float(row["admissions"])

    all_dates = df["date"].tolist()
    last_date = all_dates[-1]
    last_val = date_to_val[last_date]

    # Compute gap
    gap = (target_end_date - last_date).days

    if gap <= 21:
        # Short-lag: linear trend extrapolation
        n_points = min(4, len(df))
        if n_points < 3:
            forecast = last_val
        else:
            y = df["admissions"].tail(n_points).values.astype(float)
            x = np.arange(n_points, dtype=float)
            # Fit linear regression: y = slope * x + intercept
            slope, intercept = np.polyfit(x, y, 1)
            # Extrapolate one step ahead: x = n_points
            forecast = slope * n_points + intercept
            # Clip to [0, 3 * last_val]
            forecast = max(0.0, min(forecast, 3.0 * last_val))
    else:
        # Long-lag: parent's bounded YoY ratio prior logic
        # Helper: get value at a target date with nearest-within-3-days tolerance
        def get_value(target_date):
            """Get value at target_date, allowing nearest within 3 days."""
            if target_date in date_to_val:
                return date_to_val[target_date]
            best_val = None
            best_dist = 4  # must be <= 3
            for d in all_dates:
                dist = abs((d - target_date).days)
                if dist <= 3 and dist < best_dist:
                    best_dist = dist
                    best_val = date_to_val[d]
            return best_val

        # prev_target: value at target_end_date - 364 (nearest within 3 days)
        t364_date = target_end_date - pd.Timedelta(days=364)
        prev_target = get_value(t364_date)

        # Compute ratio_recent: up to 3 latest dates with paired values 364 days earlier
        current_vals = []
        paired_vals = []
        for d in reversed(all_dates):
            if len(current_vals) >= 3:
                break
            paired_date = d - pd.Timedelta(days=364)
            paired_val = get_value(paired_date)
            if paired_val is not None:
                current_vals.append(date_to_val[d])
                paired_vals.append(paired_val)

        if current_vals and paired_vals and sum(paired_vals) > 0:
            ratio_recent = (sum(current_vals) / len(current_vals)) / (
                sum(paired_vals) / len(paired_vals)
            )
        else:
            ratio_recent = 1.0

        # Clip ratio to [0.25, 4]
        ratio_recent = max(0.25, min(4.0, ratio_recent))

        # Compute seasonal
        if prev_target is not None:
            seasonal = prev_target * ratio_recent
        else:
            seasonal = last_val

        # Branch on gap
        if gap <= 60:
            forecast = 0.7 * seasonal + 0.3 * last_val
        else:
            if prev_target is not None:
                forecast = seasonal
            else:
                forecast = last_val

        # Cap forecast to [0, 4*max(1, last, prev_target if available else 0, seasonal)]
        cap_candidates = [1.0, last_val]
        if prev_target is not None:
            cap_candidates.append(prev_target)
        cap_candidates.append(seasonal)
        cap = 4.0 * max(cap_candidates)
        forecast = max(0.0, min(forecast, cap))

    # Ensure finite and nonnegative
    if not np.isfinite(forecast) or forecast < 0:
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(forecast)}, f)


if __name__ == "__main__":
    main()
```