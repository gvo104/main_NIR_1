

```python
"""
Multi-week smoothed seasonal ratio forecaster for weekly Illinois influenza hospital admissions.

Mechanism: Instead of computing a single seasonal ratio from the last observation,
this implementation averages the 52-week seasonal ratio over the last 3 available
weeks. For each of the 3 most recent weeks (last_date, last_date - 7, last_date - 14),
it computes the ratio of the current week's value to the same week 364 days prior.
The mean of available ratios (where both values exist and prior > 0) is clipped to
[0.25, 4] and applied to the previous-year target value.

For short gaps (<=21 days between last observation and target end date), the smoothed
seasonal ratio captures the current season's relative strength versus last year with
reduced single-week noise. For large gaps (>21 days), the previous-year target value
is used directly since recent observations are from a different season.

Applicability: Most effective for the 28 fourteen-day origins where the last
observation is one week before the target. The 364-day offset preserves day-of-week
alignment. Falls back to last observation value when prior-year data is unavailable
or zero.

Deviation: None from the planner direction. The implementation follows the specified
formula exactly: for i in range(3), compute ratio_i = val_i / prior_i where both
exist and prior_i > 0; prediction = target_prior * clip(mean(ratios), 0.25, 4.0)
for short gaps; prediction = target_prior for large gaps.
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

    # Compute target_prior: value at target_end_date - 364 days
    target_prior_date = target_end_date - pd.Timedelta(days=364)
    target_prior = get_value(target_prior_date)

    # Fallback function
    def fallback():
        if last_val is not None and np.isfinite(last_val):
            return max(0.0, float(last_val))
        return 0.0

    if gap <= 21:
        # Short-lag branch: multi-week smoothed seasonal ratio
        ratios = []
        for i in range(3):
            date_i = last_date - pd.Timedelta(days=7 * i)
            val_i = get_value(date_i)
            prior_i_date = date_i - pd.Timedelta(days=364)
            prior_i = get_value(prior_i_date)
            if val_i is not None and prior_i is not None and prior_i > 0:
                ratios.append(val_i / prior_i)

        if len(ratios) >= 1 and target_prior is not None and target_prior > 0:
            mean_ratio = float(np.mean(ratios))
            mean_ratio = float(np.clip(mean_ratio, 0.25, 4.0))
            prediction = target_prior * mean_ratio
        else:
            prediction = last_val
    else:
        # Large gap branch: use previous-year target directly
        if target_prior is not None and target_prior >= 0:
            prediction = target_prior
        else:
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