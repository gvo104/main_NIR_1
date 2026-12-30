

```python
"""
Damped seasonal ratio scaling for long-lag origins in weekly Florida influenza
hospital admissions forecasting.

Mechanism:
1. Read task.json for target_end_date and history.csv for observations.
2. Compute lag_days = (target_end_date - last_obs_date).days.
3. Compute persistence = last observed admissions value.
4. Compute annual analogue date = target_end_date - 364 days (preserves day-of-week).
5. Find analogue_value using a 14-day window around the analogue date
   (mean of all rows within 14 days; fallback to closest within 21 days;
    fallback to persistence if nothing close enough).
6. If lag_days > 28 (long-lag path):
   a. Compute ratio_anchor_date = last_obs_date - 364 days.
   b. Find the row in history closest to ratio_anchor_date within 14 days.
   c. If found and its value > 0:
        ratio = persistence / anchor_value
        damped_ratio = 1.0 + 0.3 * (ratio - 1.0)
        damped_ratio = clip(damped_ratio, 0.5, 2.0)
        scaled_analogue = analogue_value * damped_ratio
   d. If anchor not found or anchor value == 0: scaled_analogue = analogue_value.
   e. prediction = 0.3 * persistence + 0.7 * scaled_analogue.
7. If lag_days <= 28 (short-lag path):
   prediction = 0.7 * persistence + 0.3 * analogue_value (parent logic unchanged).
8. Clip to 0.0, verify finiteness, write prediction.json.

Rationale: For long-lag origins (>28 days), the last observation's calendar
position may have a different flu intensity than the same position last year.
A damped year-over-year ratio (damping factor 0.3) at the last common calendar
position captures intensity shifts without the overcorrection of a full ratio.
The damping and clipping prevent extreme scaling, and the mechanism only
applies to long-lag origins where the analogue dominates the blend.

No material deviation from the assigned direction.
"""

import json
import os
import numpy as np
import pandas as pd


def find_analogue_value(df, analogue_date):
    """Find the analogue value using 14-day window logic with 21-day fallback."""
    date_diffs = (df["date"] - analogue_date).abs()
    within_14 = date_diffs <= pd.Timedelta(days=14)
    window_14_indices = df.index[within_14].tolist()

    if len(window_14_indices) >= 1:
        return float(df.loc[window_14_indices, "admissions"].mean())
    else:
        within_21 = date_diffs <= pd.Timedelta(days=21)
        window_21_indices = df.index[within_21].tolist()

        if len(window_21_indices) == 0:
            return None  # Signal fallback to persistence
        else:
            min_diff_idx = int(date_diffs.idxmin())
            return float(df.loc[min_diff_idx, "admissions"])


def find_anchor_value(df, anchor_date):
    """Find the value of the row closest to anchor_date within 14 days.
    Returns None if no row found within 14 days."""
    date_diffs = (df["date"] - anchor_date).abs()
    within_14 = date_diffs <= pd.Timedelta(days=14)
    window_indices = df.index[within_14].tolist()

    if len(window_indices) == 0:
        return None

    # Use the closest row within the 14-day window
    min_diff_idx = int(date_diffs[window_indices].idxmin())
    return float(df.loc[min_diff_idx, "admissions"])


def main():
    # Read task.json for target_end_date
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    # Fallback: insufficient history
    if n_rows < 2:
        prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Step 1: Compute lag
    last_obs_date = df["date"].iloc[-1]
    lag_days = (target_end_date - last_obs_date).days

    # Step 2: Persistence
    persistence = float(df["admissions"].iloc[-1])

    # Step 3: Annual analogue date (364 days = 52 weeks, preserves day-of-week)
    analogue_date = target_end_date - pd.Timedelta(days=364)

    # Step 4: Find analogue value
    analogue_value = find_analogue_value(df, analogue_date)

    if analogue_value is None:
        # No row close enough, use persistence
        prediction = persistence
        prediction = max(0.0, prediction)
        if not np.isfinite(prediction):
            prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Step 5: Blend based on lag
    if lag_days <= 28:
        # Short-lag path: parent logic unchanged
        prediction = 0.7 * persistence + 0.3 * analogue_value
    else:
        # Long-lag path: damped seasonal ratio scaling
        ratio_anchor_date = last_obs_date - pd.Timedelta(days=364)
        anchor_value = find_anchor_value(df, ratio_anchor_date)

        if anchor_value is not None and anchor_value > 0:
            ratio = persistence / anchor_value
            damped_ratio = 1.0 + 0.3 * (ratio - 1.0)
            damped_ratio = max(0.5, min(damped_ratio, 2.0))
            scaled_analogue = analogue_value * damped_ratio
        else:
            # Fallback: no anchor found or anchor value is 0
            scaled_analogue = analogue_value

        prediction = 0.3 * persistence + 0.7 * scaled_analogue

    # Step 6: Safety check
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = max(0.0, persistence)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```