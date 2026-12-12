```python
"""
Short-lag latest-value persistence with seasonal long-lag for weekly CA flu admissions.

Mechanism:
- Read ./input/task.json and ./input/history.csv, sort by date.
- If n == 0 or no finite admissions, write 0.
- Compute lag_days = (target_end_date - last_obs_date).days.
- If lag_days <= 28: prediction = last finite admissions (persistence).
  Rationale: the 28 lag-14 origins dominate MAE, and the latest released
  admissions are the safer short-horizon level signal compared to seasonal
  ratio methods that dilute the most recent value's weight.
- If lag_days > 28 (long-lag / seasonal gap):
  prior_date = target_end_date - timedelta(364)
  Find the closest finite historical row to prior_date.
  If its date distance is <= 21 days: prediction = that admissions value.
  Otherwise: prediction = mean of finite admissions in the last min(4, n) rows,
  or 0 if none are finite.
- Final safety: if prediction is not finite, use median of finite admissions;
  if that is also unavailable, use 0. Then max(0, prediction).

Applicability: Designed to improve on the parent's seasonal-ratio approach
in the short-lag regime by simply persisting the latest observation, which
performs better in the level-regime weeks that dominate the 35-origin MAE.
The long-lag branch preserves the parent's prior-year seasonal logic with a
slightly relaxed 21-day tolerance.

Deviation note: The short-lag branch is simplified from the parent's
seasonal-ratio to pure persistence based on empirical evidence that the
28 lag-14 origins (where persistence scores ~525.77 MAE) outperform the
seasonal ratio (~589.21 aggregate). The long-lag tolerance is widened from
14 to 21 days to reduce fallback frequency in the 161-203 day gap regime.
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

        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28:
            # Short-lag: persistence on last finite admissions
            prediction = last_finite_value
        else:
            # Long-lag: prior-year seasonal
            prior_date = target_end_date - timedelta(days=364)
            prior_ts = pd.Timestamp(prior_date)

            # Find closest finite historical row to prior_date
            date_diffs = (df["date"] - prior_ts).abs()
            # Only consider rows with finite admissions
            date_diffs[~finite_mask] = pd.Timedelta(days=10**6)
            idx_closest = date_diffs.idxmin()
            closest_date = df["date"].iloc[idx_closest]
            closest_value = float(df["admissions"].iloc[idx_closest])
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