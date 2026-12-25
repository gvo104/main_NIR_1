

```python
"""
Exponential weighted average (level estimate) for short-lag origins with multi-year seasonal average for long-lag origins.

Mechanism:
- Read task.json and history.csv.
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 28:
    Take the last up-to-5 admission values (most recent last).
    Compute EWA = sum over i=0..n-1 of lambda*(1-lambda)^i * x_{n-1-i} where lambda=0.6
    and x_{n-1} is the most recent value.
    If fewer than 2 values, forecast = last value (or 0 if empty).
- If lag_days > 28: multi-year seasonal average (same as parent).
- Clip to [0, inf]. Ensure finite.

Applicability: For short-lag origins, the EWA provides a smoothed level estimate
that is robust to single-week spikes. When the most recent week is an outlier
relative to preceding weeks (common in influenza onset/peak), the EWA gives a
more stable estimate than momentum extrapolation.

Deviation from parent: Replaces damped momentum (last + 0.4*(last-prev)) with
EWA of last 5 values for short-lag origins, as specified by direction n027-d001.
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
        # Short lag: EWA of last up-to-5 values
        if len(df) == 0:
            forecast = 0.0
        elif len(df) == 1:
            forecast = float(df["admissions"].iloc[-1])
        else:
            # Take last up-to-5 values
            n = min(5, len(df))
            recent = df["admissions"].iloc[-n:].values.astype(float)

            lambda_ = 0.6
            # EWA = sum over i=0..n-1 of lambda*(1-lambda)^i * x_{n-1-i}
            # x_{n-1} is the most recent (last element of recent array)
            ewa = 0.0
            for i in range(n):
                weight = lambda_ * ((1 - lambda_) ** i)
                ewa += weight * recent[n - 1 - i]
            forecast = ewa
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