```python
"""
Lag-stratified persistence and prior-year forecasting for weekly CA influenza hospital admissions.

Mechanism:
- Read task.json for target_end_date and history.csv for observations.
- Sort by date.
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 28 (short-lag): prediction = median of the last min(2, n) admissions values (persistence).
- If lag_days > 28 (long-lag): compute prior_date = target_end_date - 364 days; find the row in history whose date is within 14 days of prior_date (minimum absolute difference); if found, prediction = that row's admissions value; if not found, fall back to median of last min(2, n) admissions.
- Clamp prediction to max(0, prediction).
- If history is empty, prediction = 0.0.

Rationale:
The parent's additive blend (0.9/0.7 weight on recent) dilutes both the short-lag persistence signal and the long-lag seasonal signal. Using pure persistence for short-lag origins and the prior-year same-week value directly for long-lag origins should reduce MAE by removing the dilution that pulls forecasts away from the most informative anchor in each regime.

Deviation from planner: None. The implementation follows the specified formula exactly.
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

        # Recent level: median of last min(2, n) admissions
        recent_count = min(2, n)
        recent_level = float(df["admissions"].iloc[-recent_count:].median())

        if lag_days <= 28:
            # Short-lag: pure persistence
            prediction = recent_level
        else:
            # Long-lag: prior-year same-week value
            prior_date = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - prior_date).abs()
            min_diff_pos = int(date_diffs.values.argmin())
            min_diff = date_diffs.iloc[min_diff_pos]

            if min_diff <= pd.Timedelta(days=14):
                prediction = float(df["admissions"].iloc[min_diff_pos])
            else:
                # Fallback: no observation within 14 days of prior_date
                prediction = recent_level

    # Clamp to finite nonnegative
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```