

```python
"""
Long-lag nearest 52-week seasonal repeat for weekly California influenza
hospital admissions.

Mechanism:
- Compute target_lag_days = (target_end_date - last_observed_date).days
- If target_lag_days <= 28: forecast = last observed admissions (persistence).
- If target_lag_days > 28:
  - Iterate k=1,2,3,4,5:
    - anchor = target_end_date - 364*k days
    - Stop iteration if anchor + 14 days < first observed date
    - If a history date exactly equals anchor, use that value and stop
    - Otherwise, among rows within 14 calendar days of anchor, choose the row
      with minimum absolute distance (ties broken by earlier date); use its
      value and stop
  - If no row found for any k, fall back to multi-year seasonal average
    (unweighted mean of all rows within 14 days of target_end_date - 364*k
    for k=1..9), or mean(admissions) if empty, or 0.0 if history is empty.
- Clip to nonnegative, ensure finite.

Deviation from parent: Replaces the harmonic regression (n>=104) and the
multi-year seasonal average as the primary long-lag mechanism with a direct
nearest-52-week seasonal repeat. This ties the forecast to the target date's
exact prior-year week rather than a parametric extrapolation or a diluted
multi-year average, reducing trend-extrapolation error for stale origins.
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

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    dates = pd.DatetimeIndex(df["date"].values)
    y = df["admissions"].values.astype(float)
    n = len(df)

    if n == 0:
        prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    last_observed_date = dates[-1]
    target_lag_days = (target_end_date - last_observed_date).days

    if target_lag_days <= 28:
        # Short lag: persistence (last observed value)
        prediction = float(y[-1])
    else:
        # Long lag: nearest 52-week seasonal repeat
        prediction = None
        first_date = dates[0]

        # Main loop: k=1,2,3,4,5
        for k in range(1, 6):
            anchor = target_end_date - pd.Timedelta(days=364 * k)

            # Stop if even the latest possible matching date is before
            # the first observation (subsequent k will be even earlier)
            if anchor + pd.Timedelta(days=14) < first_date:
                break

            # Check for exact date match
            exact_mask = (dates == anchor)
            if exact_mask.any():
                prediction = float(y[exact_mask][0])
                break

            # Find nearest within 14 days
            date_diffs = np.abs((dates - anchor).days).values
            within_mask = date_diffs <= 14
            if within_mask.any():
                # Among those within 14 days, find minimum distance
                # Ties broken by earlier date
                candidates = np.where(within_mask)[0]
                candidate_diffs = date_diffs[candidates]

                # Find minimum distance
                min_diff = np.min(candidate_diffs)
                # Among those with min distance, pick earliest date
                tied = candidates[candidate_diffs == min_diff]
                tied_dates = dates[tied]
                earliest_idx = tied[np.argmin(tied_dates)]

                prediction = float(y[earliest_idx])
                break

        # Fallback: multi-year seasonal average (parent's approach)
        if prediction is None:
            collected_values = []
            for k in range(1, 10):
                anchor_date = target_end_date - pd.Timedelta(days=364 * k)
                if anchor_date + pd.Timedelta(days=14) < first_date:
                    break
                date_diffs = np.abs((dates - anchor_date).days).values
                mask = date_diffs <= 14
                if mask.any():
                    collected_values.extend(y[mask].tolist())

            if collected_values:
                prediction = float(np.mean(collected_values))
            else:
                prediction = float(np.mean(y))

    # Clip to nonnegative
    prediction = max(0.0, prediction)

    # Safety: ensure finite
    if not np.isfinite(prediction):
        prediction = float(np.mean(y))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```