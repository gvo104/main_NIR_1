

```python
"""
Most-recent seasonal baseline forecaster for weekly Illinois influenza hospital admissions.

Mechanism: For short gaps (<=21 days between last observation and target end date),
uses the seasonal ratio logic: ratio = last_val / last_prior clipped to [0.25, 4],
prediction = target_prior * ratio.

For large gaps (>21 days), uses the most recent available prior-year value at the
target week as the seasonal baseline. Scans k=1, 2, 3 in order; the first finite
value found at target_end_date - 364*k days (with 3-day tolerance) is the prediction.
This avoids diluting the signal with older, potentially atypical seasons.

Applicability: Most effective for the 7 large-gap origins (161-203 days) where the
last observation is far from the target. Using k=1 when available provides a cleaner
seasonal anchor than averaging multiple years.

Deviation: None from the planner direction. The implementation follows the specified
formula exactly: for large gaps, scan k=1,2,3 and use the first found value.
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
    df = df.sort_values("date").reset_index(drop=True)

    # Keep only observations published by issue_date
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    # Handle edge case: empty history
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Build date -> value mapping
    date_to_val = {}
    for _, row in df.iterrows():
        date_to_val[row["date"]] = float(row["admissions"])

    all_dates = df["date"].tolist()
    last_date = all_dates[-1]
    last_val = date_to_val[last_date]

    # Helper: get value at a target date with nearest-within-3-days tolerance
    def get_value(target_date):
        """Get value at target_date, allowing nearest within 3 days."""
        if target_date in date_to_val:
            return date_to_val[target_date]
        best_val = None
        best_dist = 4  # must be <= 3
        for d in all_dates:
            dist = abs((d - target_date).days)
            if dist <= 3 and dist < best_dist:
                best_dist = dist
                best_val = date_to_val[d]
        return best_val

    # Compute gap in days
    gap = (target_end_date - last_date).days

    # Fallback function
    def fallback():
        if last_val is not None and np.isfinite(last_val):
            return max(0.0, float(last_val))
        return 0.0

    if gap <= 21:
        # Short-lag branch: seasonal ratio
        target_prior_date = target_end_date - pd.Timedelta(days=364)
        target_prior = get_value(target_prior_date)

        last_prior_date = last_date - pd.Timedelta(days=364)
        last_prior = get_value(last_prior_date)

        if (
            last_prior is not None
            and last_prior > 0
            and target_prior is not None
            and target_prior > 0
        ):
            ratio = last_val / last_prior
            ratio = float(np.clip(ratio, 0.25, 4.0))
            prediction = target_prior * ratio
        else:
            prediction = last_val
    else:
        # Large gap branch: most-recent seasonal baseline
        prediction = None
        for k in [1, 2, 3]:
            date_k = target_end_date - pd.Timedelta(days=364 * k)
            val_k = get_value(date_k)
            if val_k is not None:
                prediction = val_k
                break

        if prediction is None:
            prediction = last_val

    # Clamp to finite nonnegative
    if not np.isfinite(prediction):
        prediction = fallback()
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```