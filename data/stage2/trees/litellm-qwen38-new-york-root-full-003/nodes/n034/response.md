

```python
#!/usr/bin/env python3
"""
Simple weighted blend for short lags in weekly NY influenza hospital admissions forecasting.

Mechanism:
- Compute gap_days = (target_end_date - last_date).days
- If gap_days <= 21 (short lag):
  - last_obs = last admissions value
  - seasonal_analogue_target = admissions at the row closest to (target_end_date - 364d) within 21 days (ties → earlier)
  - If seasonal_analogue_target is None: forecast = last_obs
  - Else: forecast = 0.6 * last_obs + 0.4 * seasonal_analogue_target
- If 22 <= gap_days <= 60 (medium lag):
  - forecast = 0.5 * mean(last 3) + 0.5 * seasonal_analogue_target (or mean(last 3) if analogue is None)
- If gap_days > 60 (long lag):
  - forecast = 0.9 * seasonal_analogue_target + 0.1 * mean(last 3) (or mean(last 3) if analogue is None)
- Clip to nonnegative, NaN to 0.
- Fallback: if history is empty, write 0.0.

Rationale: The parent's prior-year ratio scaling (target_value/base_value clipped to [0.5, 3.0])
introduces instability when base values are small or when the prior-year pattern diverges from
the current season. A fixed 0.6/0.4 blend tilts toward the current level to capture momentum
in the most common 14-day lag origins while still incorporating seasonal information.
This recovers the performance of n007 (MAE 306.70) which used a 50/50 blend, while tilting
slightly toward the current observation.
"""

import json
import os
import pandas as pd
import numpy as np


def find_closest(df, target_date, max_days=21):
    """Find the row in df closest to target_date within max_days. Ties → earlier date."""
    diffs = (df["date"] - target_date).abs()
    min_diff = diffs.min()
    if min_diff > pd.Timedelta(days=max_days):
        return None
    candidates = df[diffs <= pd.Timedelta(days=max_days)]
    cand_diffs = (candidates["date"] - target_date).abs()
    min_cand_diff = cand_diffs.min()
    tied = candidates[cand_diffs == min_cand_diff]
    earliest_idx = tied["date"].idxmin()
    return float(df.loc[earliest_idx, "admissions"])


def main():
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

    # Find seasonal analogue target: closest to (target_end_date - 364d) within 21 days
    analogue_date = target_end_date - pd.Timedelta(days=364)
    seasonal_analogue_target = find_closest(df, analogue_date, max_days=21)

    # Branch based on gap_days
    if gap_days <= 21:
        last_obs = float(df["admissions"].iloc[-1])
        if seasonal_analogue_target is None:
            forecast = last_obs
        else:
            forecast = 0.6 * last_obs + 0.4 * seasonal_analogue_target
    elif gap_days <= 60:
        n = min(3, len(df))
        recent_mean = float(df["admissions"].iloc[-n:].mean())
        if seasonal_analogue_target is not None:
            forecast = 0.5 * recent_mean + 0.5 * seasonal_analogue_target
        else:
            forecast = recent_mean
    else:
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