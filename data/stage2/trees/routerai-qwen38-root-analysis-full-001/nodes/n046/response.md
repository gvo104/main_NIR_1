```python
#!/usr/bin/env python3
"""
Damped prior-year 2-week transition for short-lag origins.

Mechanism:
- Short-lag regime (target_lag_days <= 14): Scale the last observed value by a
  damped prior-year growth factor. Compute g = b/a where a is the admissions
  value at the history date closest to (last_date - 364 days) and b is the
  value at the history date closest to (target_end_date - 364 days). The
  forecast is last_value * (1 + 0.5 * (g - 1)), which blends persistence with
  the prior-year seasonal transition over the same 2-week interval. The 0.5
  damping factor limits the impact of week-to-week noise in the prior-year
  ratio. Falls back to pure persistence if a <= 0 or b is not finite.

- Long-lag regime (target_lag_days > 14): Annual analogue (value at the
  history date closest to target_end_date - 364 days). If fewer than 55 rows,
  use the median of all observations.

Fallbacks:
- 0 rows: predict 0.0
- 1 row: predict that value
- Clip to nonnegative.

This improves on the parent (pure persistence for short-lag, MAE 6235.57) by
incorporating the prior-year seasonal transition that occurs over the same
2-week interval, which is particularly informative during onset and decline
weeks when the level is changing rapidly.
"""

import json
import os

import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = task.get("issue_date")

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter by issue_date if present (safety: history should already be filtered)
    if issue_date is not None:
        issue_ts = pd.Timestamp(issue_date)
        df = df[df["date"] <= issue_ts].reset_index(drop=True)

    n_rows = len(df)

    if n_rows == 0:
        prediction = 0.0
    elif n_rows == 1:
        prediction = float(df["admissions"].iloc[0])
    else:
        last_observed_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_observed_date).days

        if target_lag_days <= 14:
            # Short-lag: damped prior-year transition
            last_value = float(df["admissions"].iloc[-1])

            prior_target_date = target_end_date - pd.Timedelta(days=364)
            prior_last_date = last_observed_date - pd.Timedelta(days=364)

            # Find closest history date to prior_last_date (ties broken by earlier date
            # since df is sorted ascending and idxmin returns first occurrence)
            date_diffs_a = (df["date"] - prior_last_date).abs()
            idx_a = date_diffs_a.idxmin()
            a = float(df.loc[idx_a, "admissions"])

            # Find closest history date to prior_target_date
            date_diffs_b = (df["date"] - prior_target_date).abs()
            idx_b = date_diffs_b.idxmin()
            b = float(df.loc[idx_b, "admissions"])

            if a > 0 and np.isfinite(b):
                g = b / a
                prediction = last_value * (1.0 + 0.5 * (g - 1.0))
            else:
                prediction = last_value
        else:
            # Long-lag: annual analogue
            if n_rows >= 55:
                target_minus_52 = target_end_date - pd.Timedelta(days=364)
                date_diffs = (df["date"] - target_minus_52).abs()
                idx = date_diffs.idxmin()
                prediction = float(df.loc[idx, "admissions"])
            else:
                prediction = float(df["admissions"].median())

    # Ensure finite and nonnegative
    prediction = float(prediction)
    if not np.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```