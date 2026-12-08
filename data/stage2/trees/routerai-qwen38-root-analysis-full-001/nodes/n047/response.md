```python
#!/usr/bin/env python3
"""
Stale-level guarded annual anchor for weekly US influenza hospital admissions.

Mechanism:
- Short-lag regime (target_lag_days <= 14): Pure persistence (last observed value).
  The 2-week gap is short relative to the seasonal timescale, so the last value
  is the best available estimate.

- Long-lag regime (target_lag_days > 14): Annual anchor blended with a small
  stale-level guard. The annual anchor (value at the history date closest to
  target_end_date - 364 days) captures the seasonal signal. A weight of 0.1 on
  the last observed value acts as a guard against outlier anchors: if the
  prior-year week is anomalously high or low, the stale level pulls the
  forecast slightly toward the recent regime. The annual anchor remains
  dominant (weight 0.9).

  If history has fewer than 55 rows (insufficient to cover a full year),
  fall back to the median of all admissions.

Fallbacks:
- 0 rows: predict 0.0
- 1 row: predict that value
- Non-finite or negative: clip to 0.0

Deviation from parent: The parent used pure annual anchor for long-lag origins.
This adds a 0.1 weight on the last observed value as a guard, per direction
n022-d001. The expected effect is a small MAE reduction on long-lag origins
where the prior-year anchor is an outlier, with limited harm because the
annual anchor remains dominant at 0.9 weight.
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

    # Filter by issue_date if present (safety; history should already be filtered)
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
        last_value = float(df["admissions"].iloc[-1])
        target_lag_days = (target_end_date - last_observed_date).days

        if target_lag_days <= 14:
            # Short-lag: pure persistence (last observed value)
            prediction = last_value
        else:
            # Long-lag: annual anchor with stale-level guard
            if n_rows >= 55:
                anchor_date = target_end_date - pd.Timedelta(days=364)
                date_diffs = (df["date"] - anchor_date).abs()
                idx = date_diffs.idxmin()
                annual_anchor = float(df.loc[idx, "admissions"])

                if np.isfinite(annual_anchor):
                    # Blend: 0.9 * annual anchor + 0.1 * last observed
                    prediction = 0.9 * annual_anchor + 0.1 * last_value
                else:
                    prediction = float(df["admissions"].median())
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