

```python
#!/usr/bin/env python3
"""
Raw annual analogue for long-lag forecasting of weekly California influenza
hospital admissions.

Mechanism:
- Short-lag (gap <= 28 days): Seasonal ratio scaling blended with trend
  (identical to parent).
- Long-lag (gap > 28 days):
  1. Compute analogue_date = target_end_date - 364 days.
  2. Find the row in history.csv closest to analogue_date within 14 days.
  3. If found, forecast = that row's admissions value (raw, no adjustment).
  4. If not found, fall back to median of last 4 observations (or last
     observation if fewer than 4).
  5. Clip to nonnegative; if not finite, use last observation.

Rationale: The parent's bounded amplitude adjustment and current_anchor blend
introduce systematic bias on the 7 long-lag origins. The extreme current/prior
ratio (e.g. 152.5/26 ≈ 5.9, clipped to 1.5) and the physically meaningless
blend with April-level current_anchor into a November forecast create
distortion. Using the raw annual analogue should recover n014-level
performance (MAE ~454.5) by avoiding this distortion.

Control check: With last=151 (2024-04-27), target=2024-11-16, gap=203 days:
  analogue_date = 2024-11-16 - 364 = 2023-11-18
  Closest row to 2023-11-18 within 14 days: 2023-11-18, admissions=360
  forecast = 360
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_value(df, target_date, max_days=14):
    """Find the admissions value in df closest to target_date within max_days.

    Returns None if no row is within max_days of target_date.
    """
    date_diffs = (df["date"] - target_date).abs()
    min_diff_idx = date_diffs.idxmin()
    min_diff = date_diffs.loc[min_diff_idx]
    if min_diff <= pd.Timedelta(days=max_days):
        return float(df.loc[min_diff_idx, "admissions"])
    return None


def main():
    # Read inputs
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Get last observation
    last_row = df.iloc[-1]
    last_date = last_row["date"]
    last_admissions = float(last_row["admissions"])

    gap_days = (target_end_date - last_date).days

    if gap_days <= 28:
        # Short-lag: seasonal ratio + trend blend (same as parent)

        # Compute trend component
        if len(df) >= 2:
            prev_admissions = float(df["admissions"].iloc[-2])
            trend_fc = last_admissions + 0.3 * (last_admissions - prev_admissions)
        else:
            trend_fc = last_admissions

        # Compute seasonal ratio component
        last_year_target = target_end_date - pd.Timedelta(days=364)
        last_year_current = last_date - pd.Timedelta(days=364)

        ly_target_val = find_closest_value(df, last_year_target, max_days=21)
        ly_current_val = find_closest_value(df, last_year_current, max_days=21)

        if (
            ly_target_val is not None
            and ly_current_val is not None
            and ly_current_val > 0
        ):
            ratio = ly_target_val / ly_current_val
            seasonal_fc = last_admissions * ratio
            forecast = 0.6 * seasonal_fc + 0.4 * trend_fc
        else:
            # Fallback: either last-year row not found or zero denominator
            forecast = trend_fc
    else:
        # Long-lag: raw annual analogue (no amplitude adjustment or blend)

        # Step 1: Find annual analogue (closest row to target - 364 days within 14 days)
        analogue_date = target_end_date - pd.Timedelta(days=364)
        analogue = find_closest_value(df, analogue_date, max_days=14)

        # Step 2: If found, use raw analogue; otherwise fallback to median of last 4
        if analogue is not None:
            forecast = analogue
        else:
            # Fallback: median of last 4 observations (or last if fewer than 4)
            n = len(df)
            if n >= 4:
                forecast = float(df["admissions"].iloc[-4:].median())
            elif n >= 1:
                forecast = last_admissions
            else:
                forecast = 0.0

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