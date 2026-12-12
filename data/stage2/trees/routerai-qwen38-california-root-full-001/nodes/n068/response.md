```python
"""
Hybrid persistence + seasonal naive by lag regime for weekly CA influenza hospital admissions.

Mechanism:
- Reads task.json for target_end_date and history.csv for observations.
- Computes lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 28 (short-lag): prediction = last observed admissions (persistence).
- If lag_days > 28 (long-lag): find the observation closest to (target_end_date - 364 days)
  within a 14-day window; prediction = that observation's admissions (seasonal naive).
- Fallback for long-lag if no prior-year match within 14 days: median of all available admissions.
- Fallback if history has 0 rows: prediction = 0.0.
- Final clip: max(0, prediction).

Applicability: Short-lag origins (last observation within ~2 weeks of target) are well-served
by persistence since the last value is a strong predictor of the next week. Long-lag origins
(last observation 4-5+ months before target, typically end-of-season values) have the last
observation carry little signal about the upcoming flu peak; the prior-year same-week value
is a much better predictor of November/December intensity.

Deviation from planner: None. Implementation follows the planner direction exactly.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        lag_days = (target_end_date - last_date).days

        if lag_days <= 28:
            # Short-lag: persistence (last observed value)
            prediction = float(df["admissions"].iloc[-1])
        else:
            # Long-lag: seasonal naive (prior year same week)
            prior_target = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - prior_target).abs()
            min_diff = date_diffs.min()

            if min_diff <= pd.Timedelta(days=14):
                idx = date_diffs.idxmin()
                prediction = float(df.loc[idx, "admissions"])
            else:
                # Fallback: median of all available admissions
                prediction = float(df["admissions"].median())

    # Ensure nonnegative and finite
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```