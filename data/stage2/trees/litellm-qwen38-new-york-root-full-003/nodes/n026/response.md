

```python
"""
Seasonal analogue ratio for short-lag origins with multi-year seasonal average for long-lag origins.

Mechanism:
- Read task.json and history.csv.
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 28:
  (1) Compute swly_date = target_end_date - 364 days.
  (2) Find the row in history closest to swly_date within ±7 days; call its value swly_val.
  (3) Find the row in history closest to swly_date + 7 days within ±7 days; call its value next_val.
  (4) If swly_val > 0 and next_val is found: forecast = (last_observed / swly_val) * next_val.
  (5) Fallback: if swly_val is 0 or not found, or next_val not found, use persistence (last_observed).
- If lag_days > 28: multi-year seasonal average (for k=1..10, find closest row to
  target_end_date - 364k within ±14 days, mean all found values; fallback to median).
- Clip to [0, inf]. Ensure finite.

Applicability: For short-lag origins where the season is in a growth or decline phase,
the ratio of current season intensity to last year's same-week value captures the shape
of the seasonal trajectory better than flat persistence. For long-lag origins, averaging
the same calendar-week value across all available years reduces variance from year-to-year
fluctuation.

Deviation from parent: The parent used simple persistence (last observed value) for
short-lag origins. This replaces that with a seasonal analogue ratio that scales last
year's forward trajectory by the current season's relative intensity, which should
better capture directional movement during seasonal transitions.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_value(df, target_date, max_days=7):
    """Find the admissions value from the row closest to target_date within max_days.
    Returns None if no row is within the tolerance."""
    date_diffs = (df["date"] - target_date).abs()
    mask = date_diffs <= pd.Timedelta(days=max_days)
    if not mask.any():
        return None
    idx = date_diffs[mask].idxmin()
    return float(df.loc[idx, "admissions"])


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    last_observed_date = df["date"].max()
    last_observed = float(df["admissions"].iloc[-1])

    # Compute lag in days
    lag_days = (target_end_date - last_observed_date).days

    if lag_days <= 28:
        # Short lag: seasonal analogue ratio
        swly_date = target_end_date - pd.Timedelta(days=364)
        next_week_date = swly_date + pd.Timedelta(days=7)

        swly_val = find_closest_value(df, swly_date, max_days=7)
        next_val = find_closest_value(df, next_week_date, max_days=7)

        if swly_val is not None and swly_val > 0 and next_val is not None:
            forecast = (last_observed / swly_val) * next_val
        else:
            # Fallback: persistence
            forecast = last_observed
    else:
        # Long lag: multi-year seasonal average
        values = []
        min_date = df["date"].min()

        k = 1
        while k <= 10:
            ref_k = target_end_date - pd.Timedelta(days=364 * k)

            if (min_date - ref_k).days > 14:
                break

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