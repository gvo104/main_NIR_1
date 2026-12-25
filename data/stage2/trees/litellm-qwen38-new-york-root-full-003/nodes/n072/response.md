

```python
#!/usr/bin/env python3
"""
Intensity-scaled seasonal forecasting for short lags in weekly NY influenza hospital admissions.

Mechanism:
- Compute gap_days between last observation date and target_end_date.
- If gap_days <= 21 (short lag):
  - last_obs = last admissions value
  - target_value = admissions at row closest to (target_end_date - 364d) within 21 days (ties -> earlier)
  - base_value = admissions at row closest to (last_date - 364d) within 21 days (ties -> earlier)
  - If target_value is None: forecast = last_obs
  - Else if base_value is None or base_value <= 0: forecast = target_value
  - Else: intensity = last_obs / base_value; forecast = target_value * clip(intensity, 0.3, 3.0)
- If 21 < gap_days <= 60: 50/50 blend of recent_mean (last 3) and seasonal analogue
- If 60 < gap_days <= 100: 80/20 blend favoring seasonal analogue
- If gap_days > 100: 90/10 blend favoring seasonal analogue
- All forecasts clipped to nonnegative, NaN -> 0.

Rationale: The parent's short-lag formula 0.5*(last_obs*ratio)+0.5*target_value algebraically
equals target_value*(1+intensity)/2, which shrinks intensity toward 1.0. When the current
season is genuinely weaker (intensity < 1), this introduces upward bias. Replacing with pure
multiplicative scaling target_value*intensity removes this bias and better tracks the actual
level of the current epidemic relative to last year's same-period level.
"""

import json
import os
import pandas as pd
import numpy as np


def find_closest(df, target_date, max_days=21):
    """Find the row in df closest to target_date within max_days. Ties -> earlier date."""
    diffs = (df["date"] - target_date).abs()
    min_diff = diffs.min()
    if min_diff > pd.Timedelta(days=max_days):
        return None
    # Get all rows within max_days
    candidates = df[diffs <= pd.Timedelta(days=max_days)]
    # Among candidates, find the minimum absolute difference
    cand_diffs = (candidates["date"] - target_date).abs()
    min_cand_diff = cand_diffs.min()
    # Among those with minimum absolute diff, pick the earliest date
    tied = candidates[cand_diffs == min_cand_diff]
    earliest_idx = tied["date"].idxmin()
    return float(df.loc[earliest_idx, "admissions"])


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    last_date = df["date"].iloc[-1]
    gap_days = (target_end_date - last_date).days

    # Find seasonal analogue target (used in medium/long branches)
    analogue_date = target_end_date - pd.Timedelta(days=364)
    diffs = (df["date"] - analogue_date).abs()
    idx = diffs.idxmin()
    min_diff = diffs.loc[idx]

    if min_diff <= pd.Timedelta(days=21):
        seasonal_analogue_target = float(df["admissions"].iloc[idx])
    else:
        seasonal_analogue_target = None

    # Branch based on gap_days
    if gap_days <= 21:
        # Short lag: pure multiplicative intensity scaling
        last_obs = float(df["admissions"].iloc[-1])

        # target_value: closest to (target_end_date - 364d) within 21d, ties -> earlier
        target_analogue_date = target_end_date - pd.Timedelta(days=364)
        target_value = find_closest(df, target_analogue_date, max_days=21)

        if target_value is None:
            forecast = last_obs
        else:
            # base_value: closest to (last_date - 364d) within 21d, ties -> earlier
            base_analogue_date = last_date - pd.Timedelta(days=364)
            base_value = find_closest(df, base_analogue_date, max_days=21)

            if base_value is None or base_value <= 0:
                forecast = target_value
            else:
                intensity = last_obs / base_value
                forecast = target_value * float(np.clip(intensity, 0.3, 3.0))
    elif gap_days <= 60:
        n = min(3, len(df))
        recent_mean = float(df["admissions"].iloc[-n:].mean())
        if seasonal_analogue_target is not None:
            forecast = 0.5 * recent_mean + 0.5 * seasonal_analogue_target
        else:
            forecast = recent_mean
    elif gap_days <= 100:
        # Medium-long lag: 80/20 blend favoring seasonal analogue
        n = min(3, len(df))
        recent_mean = float(df["admissions"].iloc[-n:].mean())
        if seasonal_analogue_target is not None:
            forecast = 0.8 * seasonal_analogue_target + 0.2 * recent_mean
        else:
            forecast = recent_mean
    else:
        # Long lag (>100 days): 90/10 blend favoring seasonal analogue
        n = min(3, len(df))
        recent_mean = float(df["admissions"].iloc[-n:].mean())
        if seasonal_analogue_target is not None:
            forecast = 0.9 * seasonal_analogue_target + 0.1 * recent_mean
        else:
            forecast = recent_mean

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(forecast)}, f)


if __name__ == "__main__":
    main()
```