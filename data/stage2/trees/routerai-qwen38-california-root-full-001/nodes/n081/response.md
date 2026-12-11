```python
"""
Median-of-last-3 short-lag with outlier guard for weekly CA flu admissions.

Mechanism:
- Read ./input/task.json and ./input/history.csv, sort by date.
- Coerce admissions to numeric, filter to finite rows.
- If n_finite == 0, prediction = 0.
- Compute lag_days = (target_end_date - last_finite_obs_date).days.
- If lag_days <= 28 (short-lag):
    Take the last min(3, n_finite) finite admissions values.
    prediction = numpy.median of those values.
    (If n_finite == 1, median equals that single value, reducing to persistence.)
- If lag_days > 28 (long-lag / seasonal gap):
    prior_date = target_end_date - timedelta(364)
    Filter to finite rows, compute abs date difference from prior_date.
    Select all rows where abs_diff <= 14 days.
    If count >= 1: prediction = mean of their admissions.
    If count == 0: fallback to mean of last min(4, n_finite) finite admissions, or 0.
- Final safety: clamp to [0, inf), use median fallback if non-finite.

Deviation from parent: The parent used pure persistence (last finite value) for
short-lag origins. This direction replaces that with the median of the last 3
finite observations to reduce variance from single-week reporting noise or
transient spikes. The long-lag branch is unchanged from the parent.
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Ensure admissions column is numeric
    df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce")

    # Filter to finite rows
    finite_mask = np.isfinite(df["admissions"].values)
    finite_df = df[finite_mask].reset_index(drop=True)
    n_finite = len(finite_df)

    if n_finite == 0:
        prediction = 0.0
    else:
        last_obs_date = finite_df["date"].iloc[-1].to_pydatetime()
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28:
            # Short-lag: median of last min(3, n_finite) finite admissions
            k = min(3, n_finite)
            recent_values = finite_df["admissions"].iloc[-k:].values
            prediction = float(np.median(recent_values))
        else:
            # Long-lag: smooth prior-year estimate with 2-week window mean
            prior_date = target_end_date - timedelta(days=364)
            prior_ts = pd.Timestamp(prior_date)

            # Compute absolute date differences from prior_date
            date_diffs = (finite_df["date"] - prior_ts).abs()

            # Select rows within ±14 days
            window_mask = date_diffs <= pd.Timedelta(days=14)
            window_rows = finite_df[window_mask]

            if len(window_rows) >= 1:
                prediction = float(window_rows["admissions"].mean())
            else:
                # Fallback: mean of last min(4, n_finite) finite admissions
                last_k = min(4, n_finite)
                tail = finite_df["admissions"].iloc[-last_k:]
                prediction = float(tail.mean())

    # Final safety: ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        if n_finite > 0:
            prediction = float(finite_df["admissions"].median())
        else:
            prediction = 0.0
        prediction = max(0.0, prediction)

    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(prediction)}, f)


if __name__ == "__main__":
    main()
```