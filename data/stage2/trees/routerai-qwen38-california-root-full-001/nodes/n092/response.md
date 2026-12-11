```python
"""
Short-lag persistence with trend guard.

Mechanism:
- If lag_days <= 28 (short-lag):
  prediction = float(df['admissions'].iloc[-1])  (the last observation, i.e., persistence)
  Fallback: if not finite or < 0, use 0.0.

- If lag_days > 28 (long-lag / seasonal gap):
  1. prior_target_date = target_end_date - 364 days.
  2. Find closest history date within 21 days -> py_target_value.
  3. If py_target_value is missing, nonfinite, or <= 0, fallback to overall
     finite positive median, else last finite nonnegative value, else 0.
  4. current_ref = median of last min(4, n) observations.
  5. prior_ref_date = last_obs_date - 364 days.
  6. Find closest history date within 7 days of prior_ref_date -> prior_ref_value.
  7. If prior_ref_value is missing, nonfinite, <= 0, or < 30,
     or if current_ref is nonfinite or <= 0: prediction = py_target_value.
  8. Otherwise: raw = current_ref / prior_ref_value,
     adj = 1 + 0.25 * (raw - 1), clip adj to [0.75, 1.25],
     prediction = py_target_value * adj.
  9. Clamp to finite nonnegative.

Key difference from parent: The short-lag branch (lag_days <= 28) now uses the
last observation directly (persistence) instead of the mean of the last 4.
Rationale: flu admissions in active seasons exhibit momentum; the last observation
captures the current level better than a 4-week average when the series is trending.
The long-lag branch is unchanged from the parent.

Control trace (target_end_date=2024-11-23, last_obs=2024-11-09, lag_days=14):
- lag_days = 14 <= 28 -> short-lag branch
- prediction = float(df['admissions'].iloc[-1]) = 142.0
- 142.0 is finite and >= 0 -> prediction = 142.0 (matches expected)
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28:
            # Short-lag: persistence (last observation)
            prediction = float(df["admissions"].iloc[-1])
            if not np.isfinite(prediction) or prediction < 0:
                prediction = 0.0
        else:
            # Long-lag branch: prior-year anchor with low-base guard
            # Step 1-2: Find py_target_value
            prior_target_date = target_end_date - timedelta(days=364)
            target_ts = pd.Timestamp(prior_target_date)
            date_diffs = (df["date"] - target_ts).abs()
            idx = date_diffs.idxmin()
            min_diff_days = int(date_diffs.loc[idx].days)

            if min_diff_days <= 21:
                py_target_value = float(df["admissions"].iloc[idx])
            else:
                py_target_value = None

            # Step 3: Fallback if py_target_value is missing/nonfinite/<=0
            if (
                py_target_value is None
                or not np.isfinite(py_target_value)
                or py_target_value <= 0
            ):
                overall_median = float(df["admissions"].median())
                if np.isfinite(overall_median) and overall_median > 0:
                    prediction = overall_median
                else:
                    last_val = float(df["admissions"].iloc[-1])
                    if np.isfinite(last_val) and last_val >= 0:
                        prediction = last_val
                    else:
                        prediction = 0.0
            else:
                # Step 4: current_ref = median of last min(4, n) observations
                k = min(4, n)
                current_ref = float(np.median(df["admissions"].iloc[-k:]))

                # Step 5-6: prior_ref_date = last_obs_date - 364d, find closest within 7 days
                prior_ref_date = last_obs_date - timedelta(days=364)
                prior_ref_ts = pd.Timestamp(prior_ref_date)
                date_diffs2 = (df["date"] - prior_ref_ts).abs()
                idx2 = date_diffs2.idxmin()
                min_diff_days2 = int(date_diffs2.loc[idx2].days)

                if min_diff_days2 <= 7:
                    prior_ref_value = float(df["admissions"].iloc[idx2])
                else:
                    prior_ref_value = None

                # Step 7: Guard conditions
                if (
                    prior_ref_value is None
                    or not np.isfinite(prior_ref_value)
                    or prior_ref_value <= 0
                    or prior_ref_value < 30
                    or not np.isfinite(current_ref)
                    or current_ref <= 0
                ):
                    prediction = py_target_value
                else:
                    # Step 8: Compute ratio and adjustment
                    raw = current_ref / prior_ref_value
                    adj = 1.0 + 0.25 * (raw - 1.0)
                    adj = max(0.75, min(1.25, adj))
                    prediction = py_target_value * adj

                # Step 9: Clamp to finite nonnegative
                if not np.isfinite(prediction) or prediction < 0:
                    prediction = 0.0
                prediction = max(0.0, float(prediction))

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```