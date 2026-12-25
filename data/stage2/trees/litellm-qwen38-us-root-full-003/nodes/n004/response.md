

```python
"""
Lag-adaptive persistence-analogue blend for weekly US influenza hospital admissions.

Mechanism:
  - For short-lag origins (lag_days <= 28), the last observed value (persistence)
    is the strongest 1-week-ahead predictor, so we use it exclusively.
  - For long-lag origins (lag_days > 178), the annual analogue (value at
    target_end_date - 364 days) is more informative than a stale observation,
    so we weight it heavily (w_p = 0.2).
  - In between (28 < lag_days <= 178), we linearly interpolate the persistence
    weight from 1.0 down to 0.2.

  forecast = w_p * persistence + (1 - w_p) * annual_analogue

This addresses the parent's weakness: the parent used a pure annual analogue
for all origins, which underperforms persistence on the 28 short-lag origins
where the last observation is only 14 days stale.

Fallbacks:
  - If history has 0 rows, prediction is 0.0.
  - If annual analogue cannot be computed (insufficient history), set
    annual = persistence so the forecast equals persistence regardless of weight.
"""

import json
import os
import math
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Edge case: no history
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Persistence: last observed value
    persistence = float(df["admissions"].iloc[-1])
    last_obs_date = df["date"].iloc[-1]

    # Compute lag in days
    lag_days = (target_end_date - last_obs_date).days

    # Compute annual analogue
    anchor = target_end_date - pd.Timedelta(days=364)

    if len(df) >= 53:
        # Main mechanism: find observation closest to anchor date
        date_diffs = (df["date"] - anchor).abs()
        closest_idx = date_diffs.idxmin()
        annual = float(df.loc[closest_idx, "admissions"])
    else:
        # Fallback for short history: match by ISO week-of-year
        target_iso = target_end_date.isocalendar()
        target_week = int(target_iso[1])
        target_year = int(target_iso[0])

        iso_cal = df["date"].dt.isocalendar()
        df["_iso_week"] = iso_cal["week"].astype(int)
        df["_iso_year"] = iso_cal["year"].astype(int)

        candidates = df[
            (df["_iso_week"] == target_week) & (df["_iso_year"] != target_year)
        ]

        if len(candidates) > 0:
            candidates = candidates.sort_values("date", ascending=False)
            annual = float(candidates.iloc[0]["admissions"])
        else:
            # Last resort: closest to anchor regardless
            date_diffs = (df["date"] - anchor).abs()
            closest_idx = date_diffs.idxmin()
            annual = float(df.loc[closest_idx, "admissions"])

    # If annual is somehow not finite, fall back to persistence
    if not math.isfinite(annual):
        annual = persistence

    # Compute lag-dependent weight for persistence
    if lag_days <= 28:
        w_p = 1.0
    elif lag_days <= 178:
        w_p = 1.0 - (lag_days - 28) / 150.0 * 0.8
    else:
        w_p = 0.2

    # Ensure weight is in [0, 1]
    w_p = max(0.0, min(1.0, w_p))

    # Blend
    forecast = w_p * persistence + (1.0 - w_p) * annual

    # Ensure nonnegative and finite
    forecast = max(0.0, forecast)
    if not math.isfinite(forecast):
        forecast = persistence

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```