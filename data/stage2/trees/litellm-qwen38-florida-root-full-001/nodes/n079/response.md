

```python
"""
Season-over-season peak ratio scaling for long-lag origins, combined with seasonal window average blend.

Mechanism:
  1. Read history.csv and task.json.
  2. Compute lag_days = (target_end_date - last_obs_date).days.
  3. If lag_days <= 28: use parent logic (seasonal window average blend with volatility-adaptive alpha).
  4. If lag_days > 28 (long-lag):
     a) Season 2 window: [target_end_date - 546 days, target_end_date - 182 days]
     b) Season 1 window: [target_end_date - 910 days, target_end_date - 546 days]
     c) peak2 = max admissions in Season 2 rows; peak1 = max admissions in Season 1 rows.
     d) If both seasons have >= 4 rows and peak1 > 0: ratio = clip(peak2/peak1, 0.5, 2.0)
        Else: ratio = 1.0 (fallback to parent behavior).
     e) seasonal_target = target_end_date - 364 days. Find rows within ±14 days.
        seasonal_analogue_val = their mean (or closest row if none in window).
     f) adjusted_analogue = ratio * seasonal_analogue_val.
     g) forecast = 0.2 * last_obs_val + 0.8 * adjusted_analogue.
  5. If seasonal_gap > 21: forecast = last_obs_val (persistence fallback).
  6. Clip to [0, inf), write to ./working/prediction.json.

Rationale:
  For long-lag origins where the last observation is many months before the target,
  the seasonal analogue may come from a season of different intensity than the upcoming
  one. Scaling by the ratio of the most recent season's peak to the prior season's peak
  accounts for year-over-year intensity shifts.

Control check trace (target_end_date=2024-11-16, last_obs=2024-04-27, lag=203):
  Season 2: [2023-06-18, 2024-05-18] → includes 2023-11-18 (652), 2024-03-23 (428), etc.
  Season 1: [2021-10-24, 2023-06-18] → includes 2023-04-29 (137), etc.
  peak2 >= 652, peak1 likely << 652 → ratio > 1 (clipped to max 2.0)
  seasonal_target = 2023-11-18, exact match → seasonal_analogue_val ≈ 652
  adjusted_analogue = ratio * 652 > 652
  forecast = 0.2*266 + 0.8*(ratio*652) > 574.8 (parent value)
"""

import json
import os
import pandas as pd
import numpy as np


def main():
    # Read inputs
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open("./input/task.json") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Handle edge case: fewer than 2 rows
    if len(df) < 2:
        forecast = float(df.iloc[-1]["admissions"]) if len(df) == 1 else 0.0
        if not np.isfinite(forecast) or forecast < 0:
            forecast = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": forecast}, f)
        return

    # Last observation
    last_obs = df.iloc[-1]
    last_obs_date = last_obs["date"]
    last_obs_val = float(last_obs["admissions"])

    # Compute lag_days
    lag_days = (target_end_date - last_obs_date).days

    # Compute seasonal target and gap (used in both branches)
    seasonal_target = target_end_date - pd.Timedelta(days=364)
    date_diffs = (df["date"] - seasonal_target).abs()

    # Find all rows within ±14 days of seasonal_target
    window_mask = date_diffs <= pd.Timedelta(days=14)
    window_rows = df[window_mask]

    if len(window_rows) >= 1:
        seasonal_analogue_val = float(window_rows["admissions"].mean())
        seasonal_gap = int((window_rows["date"] - seasonal_target).abs().min().days)
    else:
        # Fall back to single closest row
        idx = date_diffs.idxmin()
        seasonal_analogue_val = float(df.loc[idx, "admissions"])
        seasonal_gap = int(date_diffs.min().days)

    if lag_days <= 28:
        # Short-lag: parent logic with volatility-adaptive alpha
        n_vals = min(4, len(df))
        recent_values = df["admissions"].iloc[-n_vals:].values.astype(float)
        if len(recent_values) >= 2 and np.mean(recent_values) > 0:
            cv = np.std(recent_values) / np.mean(recent_values)
            if cv > 0.5:
                alpha = 0.5
            else:
                alpha = 0.8
        else:
            alpha = 0.8

        if seasonal_gap > 21:
            forecast = last_obs_val
        else:
            forecast = alpha * last_obs_val + (1 - alpha) * seasonal_analogue_val
    else:
        # Long-lag: season-over-season peak ratio scaling
        # Season 2: [target_end_date - 546, target_end_date - 182]
        s2_start = target_end_date - pd.Timedelta(days=546)
        s2_end = target_end_date - pd.Timedelta(days=182)
        s2_mask = (df["date"] >= s2_start) & (df["date"] <= s2_end)
        s2_rows = df[s2_mask]

        # Season 1: [target_end_date - 910, target_end_date - 546]
        s1_start = target_end_date - pd.Timedelta(days=910)
        s1_end = target_end_date - pd.Timedelta(days=546)
        s1_mask = (df["date"] >= s1_start) & (df["date"] <= s1_end)
        s1_rows = df[s1_mask]

        # Compute ratio
        if len(s2_rows) >= 4 and len(s1_rows) >= 4:
            peak2 = float(s2_rows["admissions"].max())
            peak1 = float(s1_rows["admissions"].max())
            if peak1 > 0:
                ratio = float(np.clip(peak2 / peak1, 0.5, 2.0))
            else:
                ratio = 1.0
        else:
            ratio = 1.0

        adjusted_analogue = ratio * seasonal_analogue_val

        if seasonal_gap > 21:
            forecast = last_obs_val
        else:
            forecast = 0.2 * last_obs_val + 0.8 * adjusted_analogue

    # Ensure finite and nonnegative
    forecast = float(forecast)
    if not np.isfinite(forecast) or forecast < 0:
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```