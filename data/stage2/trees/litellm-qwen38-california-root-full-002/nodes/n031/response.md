

```python
#!/usr/bin/env python3
"""
Bounded current-amplitude adjusted annual analogue for long-lag forecasting
of weekly California influenza hospital admissions.

Mechanism:
- Short-lag (gap <= 28 days): Same as parent - seasonal ratio scaling blended
  with trend.
- Long-lag (gap > 28 days):
  a) Find the annual analogue: target_end_date - 364 days, closest row within
     14 days.
  b) Compute current_anchor = median of last 4 observations (or last if <4).
  c) Find prior_current: closest row to (last_date - 364 days) within 28 days.
  d) If analogue and prior_current both exist and prior_current > 0:
     scale = clip(current_anchor / prior_current, 0.7, 1.5)
     adjusted = analogue * scale
     forecast = 0.75 * adjusted + 0.25 * current_anchor
  e) If prior_current missing or zero: forecast = analogue (or current_anchor
     if analogue also missing).
  f) If analogue missing: fallback to current_anchor.

Rationale: For the seven long-lag origins (161-203 day gaps), the parent uses
only last year's target week and discards current level. When the recent level
is above the same prior-year period, the target-week amplitude is likely
amplified; a bounded multiplicative adjustment of the annual analogue, blended
with the recent median, should reduce systematic under-forecast on elevated
seasons and remains close to the parent when current/prior level ratio is near 1.

Control check: With last=151 (2024-04-27), target=2024-11-16, gap=203 days:
  analogue_date = 2023-11-18, analogue = 360
  current_anchor = median(150, 178, 154, 151) = 152.5
  prior_current_date = 2023-04-29, prior_current = 26
  scale = min(1.5, max(0.7, 152.5/26)) = min(1.5, 5.865) = 1.5
  adjusted = 360 * 1.5 = 540
  forecast = 0.75*540 + 0.25*152.5 = 443.125
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_value(df, target_date, max_days=21):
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
        # Long-lag: bounded current-amplitude adjusted annual analogue

        # Step 1: Find annual analogue
        analogue_date = target_end_date - pd.Timedelta(days=364)
        date_diffs = (df["date"] - analogue_date).abs()
        min_diff_idx = date_diffs.idxmin()
        min_diff = date_diffs.loc[min_diff_idx]

        if min_diff <= pd.Timedelta(days=14):
            analogue = float(df.loc[min_diff_idx, "admissions"])
        else:
            analogue = None

        # Step 2: Compute current_anchor (median of last 4)
        n = len(df)
        if n >= 4:
            current_anchor = float(df["admissions"].iloc[-4:].median())
        elif n >= 1:
            current_anchor = last_admissions
        else:
            current_anchor = 0.0

        # Step 3: Find prior_current (closest to last_date - 364 days within 28 days)
        prior_current_date = last_date - pd.Timedelta(days=364)
        prior_current = find_closest_value(df, prior_current_date, max_days=28)

        # Step 4: Apply bounded adjustment
        if analogue is not None and prior_current is not None and prior_current > 0:
            scale = min(1.5, max(0.7, current_anchor / prior_current))
            adjusted = analogue * scale
            forecast = 0.75 * adjusted + 0.25 * current_anchor
        elif analogue is not None:
            # prior_current missing or zero, use raw analogue
            forecast = analogue
        else:
            # analogue missing, use current_anchor
            forecast = current_anchor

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