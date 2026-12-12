```python
"""
Two-week average for short-lag persistence with seasonal long-lag for weekly CA flu admissions.

Mechanism:
- Read ./input/task.json and ./input/history.csv, sort by date, coerce admissions to numeric.
- If n == 0 or no finite admissions, write 0.
- Compute lag_days = (target_end_date - last_finite_obs_date).days.
- If lag_days <= 28 (short-lag):
    Take the last two finite admissions values (the most recent and second-most-recent
    finite observations). prediction = their arithmetic mean.
    If only one finite value exists in the entire history, use it (persistence fallback).
    Rationale: weekly flu admissions contain reporting noise (holidays, delayed counts).
    Averaging the last two weeks reduces variance of the predictor without meaningful
    bias because flu admissions evolve smoothly on weekly timescales.
- If lag_days > 28 (long-lag / seasonal gap):
    prior_date = target_end_date - timedelta(364)
    Filter to rows with finite admissions only, then find the closest row to prior_date.
    If its date distance is <= 21 days: prediction = that admissions value.
    Otherwise: prediction = mean of finite admissions in the last min(4, n) rows,
    or 0 if none are finite.
- Final safety: if prediction is not finite or negative, use median of all finite
  admissions; if that is also unavailable, use 0. Then max(0, prediction).

Deviation from parent: The short-lag branch previously used pure persistence (last
finite value only). This implementation replaces it with the arithmetic mean of the
last two finite values, a mild smoothing that damps single-week spikes or dips while
preserving the level signal. The long-lag branch is unchanged from the parent.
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
        # Find all finite indices
        finite_indices = np.where(finite_mask)[0]
        last_finite_idx = finite_indices[-1]
        last_obs_date = df["date"].iloc[last_finite_idx]
        last_finite_value = float(df["admissions"].iloc[last_finite_idx])

        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28:
            # Short-lag: two-week average of last two finite admissions
            if len(finite_indices) >= 2:
                second_last_finite_idx = finite_indices[-2]
                second_last_value = float(df["admissions"].iloc[second_last_finite_idx])
                prediction = (last_finite_value + second_last_value) / 2.0
            else:
                # Persistence fallback: only one finite value exists
                prediction = last_finite_value
        else:
            # Long-lag: prior-year seasonal
            prior_date = target_end_date - timedelta(days=364)
            prior_ts = pd.Timestamp(prior_date)

            # Filter to finite rows only BEFORE computing date differences
            df_finite = df[finite_mask].reset_index(drop=True)
            date_diffs = (df_finite["date"] - prior_ts).abs()
            idx_closest = date_diffs.idxmin()
            closest_date = df_finite["date"].iloc[idx_closest]
            closest_value = float(df_finite["admissions"].iloc[idx_closest])
            date_distance = abs((closest_date - prior_ts).days)

            if date_distance <= 21:
                prediction = closest_value
            else:
                # Fallback: mean of finite admissions in last min(4, n) rows
                last_k = min(4, n)
                tail = df["admissions"].iloc[-last_k:]
                tail_finite = tail[np.isfinite(tail.values)]
                if len(tail_finite) > 0:
                    prediction = float(tail_finite.mean())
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