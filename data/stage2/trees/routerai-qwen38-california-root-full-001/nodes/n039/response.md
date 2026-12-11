```python
"""
Smooth prior-year estimate with 2-week window mean for weekly CA flu admissions.

Mechanism:
- Read ./input/task.json and ./input/history.csv, sort by date.
- If n == 0 or no finite admissions, write 0.
- Compute lag_days = (target_end_date - last_obs_date).days.
- If lag_days <= 28: prediction = last finite admissions (persistence).
- If lag_days > 28 (long-lag / seasonal gap):
  prior_date = target_end_date - timedelta(364)
  Filter to rows with finite admissions.
  Compute abs date difference from prior_date for each finite row.
  Select all rows where abs_diff <= 14 days.
  If count >= 1: prediction = mean of their admissions.
  If count == 0: fallback to mean of last min(4, n) finite admissions, or 0 if none.
- Final safety: clamp to [0, inf), use median fallback if non-finite.

Deviation from parent: The parent used a single closest-point lookup with a 21-day
tolerance and attempted to mask non-finite rows by assigning pd.Timedelta(days=10**6),
which overflows. This direction replaces the single-point lookup with a 2-week window
mean (±14 days) to reduce variance from week-to-week noise within the epidemic.
The overflow bug is fixed by filtering to finite rows before computing date differences,
so no sentinel timedelta is needed.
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

    n = len(df)

    # Ensure admissions column is numeric
    df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce")

    # Check for any finite admissions
    finite_mask = np.isfinite(df["admissions"].values)

    if n == 0 or not finite_mask.any():
        prediction = 0.0
    else:
        # Find the last row with a finite admissions value
        finite_indices = np.where(finite_mask)[0]
        last_finite_idx = finite_indices[-1]
        last_obs_date = df["date"].iloc[last_finite_idx]
        last_finite_value = float(df["admissions"].iloc[last_finite_idx])

        lag_days = (target_end_date - last_obs_date.to_pydatetime()).days

        if lag_days <= 28:
            # Short-lag: persistence on last finite admissions
            prediction = last_finite_value
        else:
            # Long-lag: smooth prior-year estimate with 2-week window mean
            prior_date = target_end_date - timedelta(days=364)
            prior_ts = pd.Timestamp(prior_date)

            # Filter to finite rows only (avoids overflow from sentinel assignment)
            finite_df = df[finite_mask].copy()

            if len(finite_df) > 0:
                # Compute absolute date differences from prior_date
                date_diffs = (finite_df["date"] - prior_ts).abs()

                # Select rows within ±14 days
                window_mask = date_diffs <= pd.Timedelta(days=14)
                window_rows = finite_df[window_mask]

                if len(window_rows) >= 1:
                    prediction = float(window_rows["admissions"].mean())
                else:
                    # Fallback: mean of last min(4, n) finite admissions
                    last_k = min(4, len(finite_df))
                    tail = finite_df["admissions"].iloc[-last_k:]
                    prediction = float(tail.mean())
            else:
                prediction = 0.0

    # Final safety: ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        if n > 0 and finite_mask.any():
            prediction = float(df["admissions"].loc[finite_mask].median())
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