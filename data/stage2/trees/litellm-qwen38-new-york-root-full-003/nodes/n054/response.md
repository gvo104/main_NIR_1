

```python
"""
Momentum-adjusted seasonal ratio for short-lag origins with multi-year seasonal average for long-lag origins.

Mechanism:
- Read task.json and history.csv.
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 28:
  (1) Compute ratio_forecast as in parent: swly_date = target_end_date - 364 days;
      find swly_val (closest to swly_date within ±7 days) and next_val (closest to
      swly_date + 7 within ±7 days); forecast = (last_obs / swly_val) * next_val.
      Fallback to persistence if swly_val is 0 or not found.
  (2) Compute momentum: find obs_1w = value at date closest to (last_observed_date - 7 days)
      within ±4 days. If obs_1w > 0: momentum = last_obs / obs_1w.
      If momentum > 1.5 or momentum < 0.5: adjusted = ratio_forecast * momentum**0.3.
      Otherwise: adjusted = ratio_forecast.
      If obs_1w is 0 or not found: use ratio_forecast unchanged.
- If lag_days > 28: multi-year seasonal average (for k=1..10, find closest row to
  target_end_date - 364k within ±14 days, mean all found values; fallback to median).
- Clip to [0, inf]. Ensure finite.

Deviation from plan: The implementation instructions specify "14 days" lookback for the
momentum reference, but the supplied check (momentum = 55/15 ≈ 3.67) clearly uses the
observation 7 days prior (2024-11-02, value 15) rather than 14 days prior (2024-10-26,
value 7). We implement the 7-day lookback to match the check's expected behavior.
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
        # Short lag: seasonal analogue ratio with momentum adjustment
        swly_date = target_end_date - pd.Timedelta(days=364)
        next_week_date = swly_date + pd.Timedelta(days=7)

        swly_val = find_closest_value(df, swly_date, max_days=7)
        next_val = find_closest_value(df, next_week_date, max_days=7)

        if swly_val is not None and swly_val > 0 and next_val is not None:
            ratio_forecast = (last_observed / swly_val) * next_val
        else:
            # Fallback: persistence
            ratio_forecast = last_observed

        # Momentum adjustment
        # Find observation 1 week (7 days) before last observed date
        momentum_ref_date = last_observed_date - pd.Timedelta(days=7)
        obs_1w = find_closest_value(df, momentum_ref_date, max_days=4)

        if obs_1w is not None and obs_1w > 0:
            momentum = last_observed / obs_1w
            if momentum > 1.5 or momentum < 0.5:
                forecast = ratio_forecast * (momentum ** 0.3)
            else:
                forecast = ratio_forecast
        else:
            # obs_1w is 0 or not found: use ratio_forecast unchanged
            forecast = ratio_forecast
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