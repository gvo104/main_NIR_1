

```python
"""
Multi-year seasonal average for long-lag forecasting of NY influenza hospital admissions.

Mechanism:
- For short-lag origins (lag_days <= 28): forecast = mean of last 3 rows.
- For long-lag origins (lag_days > 28): for k = 1, 2, 3, ..., compute
  ref_k = target_end_date - 364*k days. For each ref_k, find the row in
  history closest to ref_k within ±14 days. Collect all found admission
  values and take their mean. If no values found, fall back to overall
  median of history.

Applicability: For long-lag origins where the most recent observation is
far from the target date, averaging the same calendar-week value across
all available years reduces variance from year-to-year fluctuation and
provides a more stable seasonal baseline than a single-year analogue.

Deviation from parent: The parent uses only k=1 (single-year analogue).
This extends to multiple years (k=1, 2, 3, ...) to smooth season-to-season
variation, which is particularly beneficial when the 2023-24 season was
anomalously strong relative to 2022-23.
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
        # Short lag: mean of last 3 rows
        n = min(3, len(df))
        forecast = float(df["admissions"].tail(n).mean())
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