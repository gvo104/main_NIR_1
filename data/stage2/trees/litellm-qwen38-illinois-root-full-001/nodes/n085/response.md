

```python
"""
Trend-seasonal blend for short-lag origins: 3-point OLS momentum blended with
prior-year same-week value.

Mechanism:
  1. Compute gap_days = (target_end_date - d_last).days where d_last is the last
     observation date in history (filtered to <= issue_date).
  2. If 0 <= gap_days <= 28 (short-lag branch):
     - Select the last up to 3 rows from history (minimum 2).
     - Fit an OLS line y = a + b*x where x_i = (date_i - d_last).days / 7.
     - Project to x_target = gap_days / 7.
     - Look up the prior-year target-week value: find_value(target_end_date - 364 days, tol=3).
     - If found and > 0: prediction = 0.75 * ols_pred + 0.25 * prior_year_value.
     - If not found or == 0: prediction = ols_pred.
     - Clamp to nonnegative.
  3. Fallback / long-gap branch (unchanged from parent):
     - Find the value at (target_end_date - 364 days) with 3-day tolerance.
     - If found, use that value.
     - Otherwise, use the last observed value, or 0 if no history.

Applicability: Best when the last observation is within ~4 weeks of the target
(short-lag origins). The 3-point OLS captures current momentum while the
prior-year same-week value provides an independent seasonal anchor, hedging
against cases where the linear extrapolation over- or under-shoots the true
seasonal level.

Deviation from parent: (a) Uses 3 points instead of 4 in the short-lag OLS fit
per the direction specification; (b) blends the OLS prediction with the
prior-year same-week value at 0.75/0.25 weights in the short-lag branch,
rather than discarding the seasonal signal entirely.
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

    # Short-lag branch: 0 <= gap_days <= 28
    if 0 <= gap_days <= 28:
        # Select last up to 3 rows (minimum 2)
        recent = df.tail(3).reset_index(drop=True)
        n = len(recent)

        if n >= 2:
            # Compute x values relative to d_last in weeks
            x = ((recent["date"] - d_last).dt.days / 7.0).values.astype(float)
            y = recent["admissions"].values.astype(float)

            # Check date span is non-zero
            if x.max() - x.min() > 0:
                # Compute OLS
                xbar = x.mean()
                ybar = y.mean()
                Sxx = np.sum((x - xbar) ** 2)

                if Sxx > 0:
                    b = np.sum((x - xbar) * (y - ybar)) / Sxx
                    a = ybar - b * xbar
                    ols_pred = a + b * x_target

                    if np.isfinite(ols_pred) and ols_pred >= 0:
                        # Look up prior-year target-week value
                        prior_year_target = target_end_date - pd.Timedelta(days=364)
                        y_prior = find_value(prior_year_target, tol_days=3)

                        if y_prior is not None and np.isfinite(y_prior) and y_prior > 0:
                            prediction = 0.75 * ols_pred + 0.25 * y_prior
                        else:
                            prediction = ols_pred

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