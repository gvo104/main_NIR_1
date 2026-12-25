

```python
#!/usr/bin/env python3
"""
Long-lag closest prior-year week analogue for weekly California influenza
hospital admissions forecasting.

Mechanism:
- Short-lag (gap <= 28 days): Same as parent - blended prior-year ratio.
  Compute target_analogue = target_end_date - 364d and ref_analogue = last_date - 364d.
  For each analogue, find the closest row within 7 days (tie: earliest). If both
  found, ref_admissions >= 5, and 0.25 <= last/ref <= 4.0, compute:
    seasonal = target_admissions * (last/ref)
    forecast = 0.5*last + 0.5*seasonal
  Otherwise, forecast = last.

- Long-lag (gap > 28 days): analogue = target_end_date - 364d.
  Select the closest row within 7 days (tie: earliest date).
  If found, prediction = that row's admissions.
  Fallbacks: mean of rows within ±14 days of analogue; else median of last 4;
  else last; else 0.0.

Deviation from parent: The parent used a ±28-day mean window for long-lag,
which scored 522.375. This version uses a 7-day closest match, which is more
specific and excludes off-peak weeks. The rationale is that the exact prior-year
week (364 days before target) is the most specific seasonal analogue, and
widening the window to ±28 days dilutes the signal with off-peak values.

Control check trace:
- target_end_date = 2024-11-16, last_date = 2024-04-27, gap = 203 > 28
- analogue = 2024-11-16 - 364d = 2023-11-18
- Closest row to 2023-11-18 within 7 days: 2023-11-18 (dist=0, admissions=360)
- prediction = 360
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_row(df, target_date, max_dist_days=7):
    """Find the row in df closest to target_date. Tie: earliest date.
    Returns admissions (float) or None if no row within max_dist_days."""
    if len(df) == 0:
        return None
    dists = (df["date"] - target_date).abs()
    min_dist = dists.min()
    if min_dist > pd.Timedelta(days=max_dist_days):
        return None
    candidates = df[dists == min_dist]
    best = candidates.iloc[0]
    return float(best["admissions"])


def main():
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    last_row = df.iloc[-1]
    last_date = last_row["date"]
    last_admissions = float(last_row["admissions"])

    gap_days = (target_end_date - last_date).days

    if gap_days <= 28:
        # Short-lag: blended prior-year ratio (unchanged from parent)
        target_analogue = target_end_date - pd.Timedelta(days=364)
        ref_analogue = last_date - pd.Timedelta(days=364)

        target_admissions = find_closest_row(df, target_analogue, max_dist_days=7)
        ref_admissions = find_closest_row(df, ref_analogue, max_dist_days=7)

        if (
            target_admissions is not None
            and ref_admissions is not None
            and ref_admissions >= 5
            and 0.25 <= last_admissions / ref_admissions <= 4.0
        ):
            seasonal = target_admissions * (last_admissions / ref_admissions)
            forecast = 0.5 * last_admissions + 0.5 * seasonal
        else:
            forecast = last_admissions
    else:
        # Long-lag: closest prior-year week analogue
        analogue_date = target_end_date - pd.Timedelta(days=364)

        closest = find_closest_row(df, analogue_date, max_dist_days=7)
        if closest is not None:
            forecast = closest
        else:
            # Fallback: mean of rows within ±14 days of analogue
            date_diffs = (df["date"] - analogue_date).abs()
            mask = date_diffs <= pd.Timedelta(days=14)
            selected = df.loc[mask, "admissions"]
            if len(selected) >= 1:
                forecast = float(selected.mean())
            else:
                n = len(df)
                if n >= 4:
                    forecast = float(df["admissions"].iloc[-4:].median())
                else:
                    forecast = last_admissions

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = last_admissions if np.isfinite(last_admissions) else 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```