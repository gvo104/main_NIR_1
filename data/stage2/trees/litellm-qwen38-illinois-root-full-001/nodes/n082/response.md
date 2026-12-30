

```python
"""
Seasonal-momentum blend (0.6 linear / 0.4 seasonal) for short-lag weekly
Illinois influenza hospital admissions.

Mechanism:
  1. Read task.json and history.csv; filter to dates <= issue_date; sort by date.
  2. Compute gap_days = (target_end_date - d_last).days.
  3. If 0 <= gap_days <= 28 (short-lag branch):
     a) Linear trend: select last 3 rows, fit OLS y = a + b*x with x_i = (date_i - d_last).days/7,
        project to x_target = gap_days/7. Call this pred_linear.
     b) Seasonal ratio: find y_target_prior at (target_end_date - 364 days) with 3-day tolerance;
        find y_dlast_prior at (d_last - 364 days) with 3-day tolerance.
        If both found and y_dlast_prior > 0, compute pred_seasonal = y_target_prior * y_last / y_dlast_prior.
     c) If both pred_linear and pred_seasonal are finite and nonnegative,
        prediction = 0.6 * pred_linear + 0.4 * pred_seasonal.
     d) If seasonal ratio unavailable (missing dates or zero denominator), fall back to pred_linear alone.
     e) If pred_linear is invalid, fall back to pred_seasonal alone.
  4. If gap_days > 28 or short-lag branch fails entirely (long-gap fallback):
     find value at (target_end_date - 364 days) with 3-day tolerance; if found use it, else use y_last, else 0.
  5. Clamp to nonnegative finite. Write to ./working/prediction.json.

Applicability: Best when the last observation is within ~4 weeks of the target
(short-lag origins). Combines current momentum (linear trend) with prior-year
seasonal shape (ratio method). The linear trend receives 0.6 weight and the
seasonal ratio 0.4, reflecting that the linear signal has lower standalone MAE
(266.5 vs 308.5) and thus lower noise.

Deviation from parent: The parent uses a 0.5/0.5 blend. This version shifts
weight toward the linear trend (0.6) and away from the seasonal ratio (0.4),
based on the observation that the seasonal ratio has higher standalone variance.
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

    # Function to find value at a target date with tolerance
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

    # Compute gap
    gap_days = (target_end_date - d_last).days
    x_target = gap_days / 7.0

    prediction = None

    # Short-lag branch: gap_days <= 28 and gap_days >= 0
    if 0 <= gap_days <= 28:
        pred_linear = None
        pred_seasonal = None

        # a) Linear trend from last 3 rows
        recent = df.tail(3).reset_index(drop=True)
        n = len(recent)

        if n >= 2:
            x = ((recent["date"] - d_last).dt.days / 7.0).values.astype(float)
            y = recent["admissions"].values.astype(float)

            if x.max() - x.min() > 0:
                xbar = x.mean()
                ybar = y.mean()
                Sxx = np.sum((x - xbar) ** 2)

                if Sxx > 0:
                    b = np.sum((x - xbar) * (y - ybar)) / Sxx
                    a = ybar - b * xbar
                    pred = a + b * x_target

                    if np.isfinite(pred) and pred >= 0:
                        pred_linear = pred

        # b) Seasonal ratio using prior-year values
        y_target_prior = find_value(
            target_end_date - pd.Timedelta(days=364), tol_days=3
        )
        y_dlast_prior = find_value(d_last - pd.Timedelta(days=364), tol_days=3)

        if (
            y_target_prior is not None
            and y_dlast_prior is not None
            and y_dlast_prior > 0
        ):
            pred_seasonal = y_target_prior * y_last / y_dlast_prior
            if not np.isfinite(pred_seasonal) or pred_seasonal < 0:
                pred_seasonal = None

        # c, d, e) Blend or fallback with 0.6/0.4 weights
        if pred_linear is not None and pred_seasonal is not None:
            prediction = 0.6 * pred_linear + 0.4 * pred_seasonal
        elif pred_linear is not None:
            prediction = pred_linear
        elif pred_seasonal is not None:
            prediction = pred_seasonal

    # Fallback / long-gap branch
    if prediction is None:
        y_target_prior = find_value(
            target_end_date - pd.Timedelta(days=364), tol_days=3
        )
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