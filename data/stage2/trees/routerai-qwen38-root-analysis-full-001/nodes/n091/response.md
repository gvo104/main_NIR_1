```python
"""
Multi-week linear trend with horizon-aware damping for short-lag origins,
with seasonal-naive fallback for long-lag origins.

Mechanism:
  1. Read task.json and history.csv. Parse dates and admissions.
  2. Filter to rows with finite admissions and date <= min(issue_date, target_end_date).
  3. Sort by date. If no rows remain, write 0.0.
  4. Compute lag_days = (target_end_date - last_date).days.
  5. If lag_days <= 120 (short-lag):
     a. Take the last min(6, n) observations.
     b. Assign x = 0, 1, 2, ... to these observations (weekly index).
     c. Fit OLS linear regression y = a + b*x.
     d. Compute x_target = (target_end_date - date_of_first_selected_obs).days / 7.
     e. Apply damping: if b > 0, multiply b by 0.8; if b < 0, multiply b by 0.9.
     f. pred = a + b_damped * x_target.
     g. Fallback: if n < 3, use parent's momentum (last + 0.5*(last-prev) or last if n==1).
  6. If lag_days > 120: use seasonal-naive (nearest observation to target_end_date - 364d
     within 14-day window; fallback to last_val).
  7. Clamp to >= 0, ensure finite, write round(pred, 2).

Rationale:
  For short lags, a 6-point linear regression averages the trend over multiple weeks,
  reducing variance from noisy individual weeks while preserving directional signal
  during seasonal transitions. The asymmetric damping (0.8 for upward, 0.9 for downward)
  accounts for the fact that admissions are bounded below by zero, so downward
  extrapolation is less likely to overshoot.

Deviation from parent: The parent uses a 2-point momentum (last + 0.5*(last-prev))
which is sensitive to single-week noise. This replaces it with a multi-point regression
that provides a more robust trend estimate.
"""

import json
import os
import numpy as np
import pandas as pd


def nearest_value(dates, values, target_date, max_gap=14):
    """Return the value of the observation closest to target_date within max_gap days, else None."""
    if len(dates) == 0:
        return None
    diffs = [abs((d - target_date).days) for d in dates]
    min_diff = min(diffs)
    if min_diff > max_gap:
        return None
    idx = diffs.index(min_diff)
    return float(values[idx])


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = task.get("issue_date")
    if issue_date is not None:
        issue_date = pd.Timestamp(issue_date)

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])

    # Filter: date <= min(issue_date, target_end_date) and finite admissions
    cutoff = (
        min(issue_date, target_end_date) if issue_date is not None else target_end_date
    )
    df = df[df["date"] <= cutoff]
    df = df[np.isfinite(df["admissions"])]
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    if n == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    dates = df["date"].tolist()
    values = df["admissions"].tolist()
    last_date = dates[-1]
    last_val = float(values[-1])

    lag_days = (target_end_date - last_date).days

    if lag_days <= 120:
        if n >= 3:
            # Multi-week linear trend with horizon-aware damping
            k = min(6, n)
            recent_dates = dates[-k:]
            recent_vals = np.array(values[-k:], dtype=float)

            # Assign x = 0, 1, 2, ... (weekly index)
            x = np.arange(k, dtype=float)
            y = recent_vals

            # Fit OLS: y = a + b*x
            b, a = np.polyfit(x, y, 1)

            # Compute x_target based on calendar distance from first selected obs
            first_selected_date = recent_dates[0]
            x_target = (target_end_date - first_selected_date).days / 7.0

            # Apply asymmetric damping
            if b > 0:
                b_damped = b * 0.8
            elif b < 0:
                b_damped = b * 0.9
            else:
                b_damped = b

            pred = a + b_damped * x_target
        else:
            # Fallback: parent's momentum for n < 3
            if n >= 2:
                prev_val = float(values[-2])
                pred = last_val + 0.5 * (last_val - prev_val)
            else:
                pred = last_val
    else:
        # Long-lag: seasonal-naive
        target_52w_ago = target_end_date - pd.Timedelta(days=364)
        tp = nearest_value(dates, values, target_52w_ago, max_gap=14)
        if tp is not None:
            pred = tp
        else:
            pred = last_val

    # Final safety: ensure finite and non-negative
    if not np.isfinite(pred) or pred < 0:
        pred = max(0.0, last_val) if np.isfinite(last_val) else 0.0

    pred = max(0.0, float(pred))

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": round(pred, 2)}, f)


if __name__ == "__main__":
    main()
```