

```python
#!/usr/bin/env python3
"""
Blended prior-year ratio for short-lag forecasting of weekly California
influenza hospital admissions.

Mechanism:
- Short-lag (gap <= 28 days): Compute target_analogue = target_end_date - 364d
  and ref_analogue = last_date - 364d. For each analogue, find the history row
  with the smallest absolute date distance (tie: earliest date). Accept only if
  distance <= 7 days. If both analogues are accepted, ref_admissions >= 5, and
  0.25 <= last_admissions/ref_admissions <= 4.0, compute:
    seasonal = target_admissions * (last_admissions / ref_admissions)
    forecast = 0.5 * last_admissions + 0.5 * seasonal
  Otherwise, forecast = last_admissions.
- Long-lag (gap > 28 days): Mean of rows within ±28d of target_end_date - 364d;
  else median of last 4 observations; else last observation.
- Clip to nonnegative; if nonfinite, use last_admissions.

Deviation from parent: The parent used pure level persistence for short-lag
(gap <= 28). This version exploits the prior-year seasonal change between the
week corresponding to the last observation and the week corresponding to
target_end_date. When the target is in an active seasonal phase (e.g., influenza
ramp-up), the prior-year ratio provides a meaningful adjustment that the
persistence baseline discards. The 50/50 blend with persistence limits downside
when the current season differs from the prior year.

Control check trace:
- target_end_date = 2024-11-23, last_date = 2024-11-09, gap = 14 <= 28
- target_analogue = 2024-11-23 - 364d = 2023-11-24
- ref_analogue = 2024-11-09 - 364d = 2023-11-09
- Closest to 2023-11-24: 2023-11-25 (dist=1d, admissions=459) → accepted
- Closest to 2023-11-09: 2023-11-11 (dist=2d, admissions=231) → accepted
- ref_admissions=231 >= 5, ratio=142/231≈0.615 ∈ [0.25, 4.0]
- seasonal = 459 * (142/231) ≈ 282.16
- forecast = 0.5*142 + 0.5*282.16 ≈ 212.08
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
    # Get all rows with minimum distance; df is sorted by date so first is earliest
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

    last_row = df.iloc[-1]
    last_date = last_row["date"]
    last_admissions = float(last_row["admissions"])

    gap_days = (target_end_date - last_date).days

    if gap_days <= 28:
        # Short-lag: blended prior-year ratio
        target_analogue = target_end_date - pd.Timedelta(days=364)
        ref_analogue = last_date - pd.Timedelta(days=364)

        target_admissions = find_closest_row(df, target_analogue, max_dist_days=7)
        ref_admissions = find_closest_row(df, ref_analogue, max_dist_days=7)

        if (target_admissions is not None
                and ref_admissions is not None
                and ref_admissions >= 5
                and 0.25 <= last_admissions / ref_admissions <= 4.0):
            seasonal = target_admissions * (last_admissions / ref_admissions)
            forecast = 0.5 * last_admissions + 0.5 * seasonal
        else:
            forecast = last_admissions
    else:
        # Long-lag: annual analogue with ±28-day window
        analogue_date = target_end_date - pd.Timedelta(days=364)
        date_diffs = (df["date"] - analogue_date).abs()
        mask = date_diffs <= pd.Timedelta(days=28)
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
        forecast = max(0.0, last_admissions)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```