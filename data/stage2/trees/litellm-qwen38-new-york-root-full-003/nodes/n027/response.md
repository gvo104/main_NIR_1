

```python
"""
Damped momentum for short-lag origins with multi-year seasonal average for long-lag origins.

Mechanism:
- Read task.json and history.csv.
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 28:
    Let last = admissions of the last row, prev = admissions of the second-to-last row.
    Compute trend = last - prev.
    Set phi = 0.4 (damping factor).
    forecast = last + phi * trend.
    Fallback: if fewer than 2 rows in history, forecast = last row's value (or 0 if empty).
- If lag_days > 28: for k = 1, 2, 3, ..., compute ref_k = target_end_date - 364*k
    days. For each ref_k, find the row in history closest to ref_k within ±14 days.
    Collect all found admission values and take their mean. If no values found,
    fall back to overall median of history.
- Clip to [0, inf]. Ensure finite.

Applicability: For short-lag origins, the damped momentum captures short-term
directional change (growth or decline) that pure persistence discards. The
damping factor 0.4 captures partial momentum without over-extrapolating.
For long-lag origins, the multi-year seasonal average reduces variance from
year-to-year fluctuation.

Deviation from parent: Replaces pure persistence (last value) with damped
momentum (last + 0.4 * (last - prev)) for short-lag origins, as specified
by direction n012-d001.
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
        # Short lag: damped momentum
        if len(df) < 2:
            # Fallback: not enough data for trend
            if len(df) == 1:
                forecast = float(df["admissions"].iloc[-1])
            else:
                forecast = 0.0
        else:
            last = float(df["admissions"].iloc[-1])
            prev = float(df["admissions"].iloc[-2])
            trend = last - prev
            phi = 0.4
            forecast = last + phi * trend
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