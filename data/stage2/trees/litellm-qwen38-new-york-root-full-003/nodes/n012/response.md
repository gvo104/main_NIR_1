

```python
"""
Persistence for short-lag origins with multi-year seasonal average for long-lag origins.

Mechanism:
- Read task.json and history.csv.
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 28: forecast = last row's admissions value (persistence).
  Rationale: influenza admissions change rapidly during season onset and decline,
  and the most recent observation captures the current trajectory better than
  averaging the last 3 values.
- If lag_days > 28: for k = 1, 2, 3, ..., compute ref_k = target_end_date - 364*k
  days. For each ref_k, find the row in history closest to ref_k within ±14 days.
  Collect all found admission values and take their mean. If no values found,
  fall back to overall median of history.

Applicability: For short-lag origins where the most recent observation is close
to the target date, persistence captures the current level. For long-lag origins
where the most recent observation is far from the target date, averaging the same
calendar-week value across all available years reduces variance from year-to-year
fluctuation.

Deviation from parent: The parent used mean of last 3 values for short-lag origins.
This replaces that with the single last value (persistence), which the planner
hypothesizes will reduce MAE on the 28 short-lag origins that dominate the score.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Compute lag in days
    lag_days = (target_end_date - df["date"].max()).days

    if lag_days <= 28:
        # Short lag: persistence (last observed value)
        forecast = float(df["admissions"].iloc[-1])
    else:
        # Long lag: multi-year seasonal average
        values = []
        min_date = df["date"].min()

        k = 1
        while k <= 10:
            ref_k = target_end_date - pd.Timedelta(days=364 * k)

            # If ref_k is more than 14 days before the earliest date, stop
            if (min_date - ref_k).days > 14:
                break

            # Find closest date within ±14 days
            date_diffs = (df["date"] - ref_k).abs()
            mask = date_diffs <= pd.Timedelta(days=14)

            if mask.any():
                idx = date_diffs[mask].idxmin()
                values.append(float(df.loc[idx, "admissions"]))

            k += 1

        if values:
            forecast = float(np.mean(values))
        else:
            forecast = float(df["admissions"].median())

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```