

```python
"""
Linear trend extrapolation for short-lag origins with multi-year seasonal
average for long-lag origins, for weekly California influenza hospital
admissions.

Mechanism:
- Compute target_lag_days = (target_end_date - last_observed_date).days
- If target_lag_days <= 28 (short lag):
  - Take the last n_recent = min(8, len(history)) observations.
  - Fit linear regression y = a + b*x where x = 0, 1, ..., n_recent-1.
  - Compute weeks_ahead = (target_end_date - last_observed_date).days / 7.
  - prediction = a + b * (n_recent - 1 + weeks_ahead).
  - If n_recent < 4, fall back to persistence (last observed value).
  - Clip to nonnegative.
- If target_lag_days > 28 (long lag):
  - Multi-year seasonal average (same as parent): for k = 1, 2, ...,
    find all history rows within ±14 days of target_end_date - 364*k.
    Prediction = mean of all collected values.
  - Fallback to overall mean if no values found.

Deviation from parent: Replaces the flat persistence forecast for short-lag
origins with a linear trend extrapolation. The hypothesis is that during
rising or falling influenza seasons, the slope of recent admissions captures
the direction of travel and will be closer to the target than the last
observed value alone.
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

    last_observed_date = dates[-1]
    target_lag_days = (target_end_date - last_observed_date).days

    if target_lag_days <= 28:
        # Short lag: linear trend extrapolation
        n_recent = min(8, n)
        if n_recent < 4:
            # Fallback: persistence when too few observations for a reliable slope
            prediction = float(y[-1])
        else:
            y_recent = y[-n_recent:]
            x = np.arange(n_recent, dtype=float)

            # Fit linear regression: y = a + b*x
            coeffs = np.polyfit(x, y_recent, 1)
            b = coeffs[0]  # slope
            a = coeffs[1]  # intercept

            weeks_ahead = (target_end_date - last_observed_date).days / 7.0
            prediction = a + b * (n_recent - 1 + weeks_ahead)
    else:
        # Long lag: multi-year seasonal average
        collected_values = []
        first_date = dates[0]

        for k in range(1, 10):
            anchor_date = target_end_date - pd.Timedelta(days=364 * k)

            # Stop if even the latest possible matching date is before
            # the first observation — no further k will yield matches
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