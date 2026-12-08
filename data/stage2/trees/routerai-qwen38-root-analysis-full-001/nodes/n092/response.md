```python
"""
Damped trend extrapolation for short-lag origins in weekly US influenza
hospital admissions forecasting.

Mechanism:
  1. Read task.json and history.csv. Parse dates and admissions.
  2. Filter to rows with finite admissions and date <= min(issue_date, target_end_date).
  3. Sort by date. If no rows remain, write 0.0.
  4. Compute lag_days = (target_end_date - last_date).days.
  5. If lag_days <= 120 (short-lag branch):
     - Take the last min(6, n) observations.
     - If n < 3, fall back to persistence (pred = last_val).
     - Fit OLS line y = a + b*x where x = 0,1,...,k-1 and y = admissions.
     - Compute steps = round(lag_days / 7).
     - If b > 0 and steps > 0: damped_increment = 0.7 * b * steps; pred = last_val + damped_increment.
     - If b <= 0 or steps == 0: pred = last_val (persistence).
     - Clamp pred to >= 0.
  6. If lag_days > 120 (long-lag branch): keep parent logic (50/50 blend of seasonal anchor and last_val).
  7. Fallback: if any computation yields non-finite or negative, use last_val clamped to 0.
  8. Write round(pred, 2) to prediction.json.

Rationale:
  For short-lag origins (14-day gap), the last 4-6 observations often show a clear
  directional trend (uptick or decline in influenza season). Pure persistence ignores
  this momentum. A damped linear trend extrapolated one week forward tracks the recent
  slope, reducing MAE on short-lag origins especially during rapid seasonal ramps.
  The damping factor of 0.7 prevents over-extrapolation during accelerating ramps.

Deviation from parent: The parent uses pure persistence for short-lag origins.
This implementation adds damped trend extrapolation when the recent slope is positive,
following planner direction n045-d000.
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
        # Short lag: damped trend extrapolation
        k = min(6, n)
        if k < 3:
            pred = last_val if np.isfinite(last_val) and last_val >= 0 else 0.0
        else:
            recent_vals = np.array(values[-k:], dtype=float)
            x = np.arange(k, dtype=float)
            # OLS: y = a + b*x
            x_mean = x.mean()
            y_mean = recent_vals.mean()
            sxx = np.sum((x - x_mean) ** 2)
            sxy = np.sum((x - x_mean) * (recent_vals - y_mean))

            if sxx == 0:
                pred = last_val if np.isfinite(last_val) and last_val >= 0 else 0.0
            else:
                b = sxy / sxx
                a = y_mean - b * x_mean
                steps = round(lag_days / 7)

                if b > 0 and steps > 0:
                    damped_increment = 0.7 * b * steps
                    pred = last_val + damped_increment
                else:
                    pred = last_val

                if not np.isfinite(pred) or pred < 0:
                    pred = last_val if np.isfinite(last_val) and last_val >= 0 else 0.0
    else:
        # Long lag: blend seasonal anchor with last observation
        target_52w_ago = target_end_date - pd.Timedelta(days=364)
        seasonal_anchor = nearest_value(dates, values, target_52w_ago, max_gap=14)
        if seasonal_anchor is not None and np.isfinite(seasonal_anchor):
            pred = 0.5 * seasonal_anchor + 0.5 * last_val
        else:
            pred = last_val if np.isfinite(last_val) and last_val >= 0 else 0.0

    # Final safety: ensure finite and non-negative
    if not np.isfinite(pred) or pred < 0:
        pred = last_val if np.isfinite(last_val) and last_val >= 0 else 0.0

    pred = max(0.0, float(pred))

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": round(pred, 2)}, f)


if __name__ == "__main__":
    main()
```