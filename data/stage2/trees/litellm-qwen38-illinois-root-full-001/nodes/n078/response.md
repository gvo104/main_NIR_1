

```python
"""
Linear trend extrapolation for short-lag origins: weekly Illinois influenza hospital admissions.

Mechanism:
  - When the last observation is recent (gap_days <= 28), fit a linear OLS trend
    to the last min(8, n) observations and extrapolate to target_end_date.
    The x-axis is integer weeks from the first observation in the window
    (x = 0, 1, ..., k-1). x_target = (target_end_date - first_date_in_window).days / 7.
    prediction = a + b * x_target, clamped to max(0, prediction).
  - When the last observation is stale (gap_days > 28), use the prior-year
    target-week value (target_end_date - 364 days, 3-day tolerance) as a
    seasonal anchor. If not found, fall back to y_last.
  - Fallback: if fewer than 3 observations in the window, use y_last.
  - If history is empty or result is nonfinite/negative, output 0.0.

Rationale: In short-lag origins (gap=14 days), admissions often show a clear
upward or downward trend over the last several weeks. A linear trend
extrapolation captures this momentum, landing between pure persistence
(which ignores slope) and the seasonal ratio (which can be noisy from
unstable denominators). Expected to reduce MAE on the 28 short-lag origins
where momentum is informative.

Deviation from parent: The parent uses a capped seasonal ratio
(y_last / y_last_prior) for short-lag origins. This implementation replaces
that with a linear trend extrapolation, which directly captures the recent
slope without depending on a potentially noisy prior-year ratio.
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

    # Get last observation
    d_last = df["date"].iloc[-1]
    y_last = float(df["admissions"].iloc[-1])

    # Compute gap in days between last observation and target
    gap_days = (target_end_date - d_last).days

    if gap_days <= 28:
        # Short-lag branch: linear trend extrapolation
        k = min(8, len(df))
        window = df.iloc[-k:].reset_index(drop=True)

        if len(window) < 3:
            prediction = y_last
        else:
            # Assign x = 0, 1, ..., k-1
            k_actual = len(window)
            x = np.arange(k_actual, dtype=float)
            y = window["admissions"].values.astype(float)

            # Fit OLS: y = a + b*x using numpy.polyfit (degree 1)
            coeffs = np.polyfit(x, y, 1)
            b = coeffs[0]  # slope
            a = coeffs[1]  # intercept

            # Compute x_target in weeks from first date in window
            first_date_in_window = window["date"].iloc[0]
            x_target = (target_end_date - first_date_in_window).days / 7.0

            prediction = a + b * x_target
            prediction = max(0.0, prediction)
    else:
        # Long-lag branch: use prior-year target-week value
        date_map = dict(zip(df["date"], df["admissions"]))
        dates = df["date"].tolist()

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

        t_364 = target_end_date - pd.Timedelta(days=364)
        y_target_prior = find_value(t_364)

        if y_target_prior is not None:
            prediction = y_target_prior
        else:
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