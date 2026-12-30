

```python
#!/usr/bin/env python3
"""
Direct seasonal multiplier from spring-to-target ratio for long-lag origins,
for weekly Texas influenza hospital admissions forecasting.

Mechanism:
- For short-lag origins (target_lag_days <= 14): use the parent's method
  unchanged (target_anchor * ratio, ratio clipped to [0.1, 5.0]).
- For long-lag origins (target_lag_days > 14):
  1. Scan back up to 4 years for historical (spring, target) pairs:
     - target_ref_k = target_end_date - 365*k
     - spring_ref_k = last_date - 365*k
     For each k, find the nearest observation within ±21 days of each ref date.
  2. For each valid pair (both anchors found, spring > 0), compute
     multiplier_k = target_val_k / spring_val_k.
  3. If at least one valid pair exists, use the median multiplier (clipped
     to [0.5, 10.0]) and predict: latest_admission * median_multiplier.
  4. If no valid pair exists, fallback to the parent's method:
     target_anchor * sqrt(ratio), where ratio = latest_admission /
     recent_anchor (clipped to [0.1, 5.0], or 1.0 if missing/zero).

Applicability:
- For long-lag origins, the direct seasonal-shape assumption (that the ratio
  of target-season level to spring level is stable across years) is more
  robust than the parent's cross-seasonal YoY ratio approach, which assumes
  the YoY change in the target season equals the square root of the YoY
  change in spring. The direct multiplier approach captures the seasonal
  amplitude ratio directly.

Deviation from plan: None. The implementation follows the planner direction.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_in_window(df, ref_date, max_days=21):
    """Find the single row in df with date closest to ref_date within max_days.
    Returns the admissions value or None if no row in window."""
    window = df[
        (df["date"] >= ref_date - pd.Timedelta(days=max_days))
        & (df["date"] <= ref_date + pd.Timedelta(days=max_days))
    ]
    if not window.empty:
        closest_idx = (window["date"] - ref_date).abs().idxmin()
        return float(df.loc[closest_idx, "admissions"])
    return None


def find_nearest_parent(df, ref_date, max_days=14):
    """Parent's anchor search: try ±max_days, then expand to ±2*max_days."""
    window = df[
        (df["date"] >= ref_date - pd.Timedelta(days=max_days))
        & (df["date"] <= ref_date + pd.Timedelta(days=max_days))
    ]
    if not window.empty:
        closest_idx = (window["date"] - ref_date).abs().idxmin()
        return float(df.loc[closest_idx, "admissions"])

    window = df[
        (df["date"] >= ref_date - pd.Timedelta(days=2 * max_days))
        & (df["date"] <= ref_date + pd.Timedelta(days=2 * max_days))
    ]
    if not window.empty:
        closest_idx = (window["date"] - ref_date).abs().idxmin()
        return float(df.loc[closest_idx, "admissions"])

    return None


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Safety: filter to rows <= target_end_date
    df = df[df["date"] <= target_end_date].reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        latest_admission = float(df["admissions"].iloc[-1])

        # Compute target_lag_days
        target_lag_days = (target_end_date - last_date).days

        if target_lag_days <= 14:
            # --- Short-lag: parent's method unchanged ---
            target_ref = target_end_date - pd.Timedelta(days=365)
            target_anchor = find_nearest_parent(df, target_ref, max_days=14)
            if target_anchor is None:
                target_anchor = float(df["admissions"].median())

            recent_ref = last_date - pd.Timedelta(days=365)
            recent_anchor = find_nearest_parent(df, recent_ref, max_days=14)
            if recent_anchor is None:
                if len(df) >= 52:
                    recent_anchor = float(df["admissions"].iloc[:52].median())
                else:
                    recent_anchor = float(df["admissions"].median())

            if recent_anchor > 0:
                ratio = latest_admission / recent_anchor
                ratio = float(np.clip(ratio, 0.1, 5.0))
            else:
                ratio = 1.0

            prediction = max(0.0, target_anchor * ratio)
        else:
            # --- Long-lag: direct seasonal multiplier ---
            multipliers = []

            # Scan back up to 4 years for (spring, target) pairs
            for k in range(1, 5):
                target_ref_k = target_end_date - pd.Timedelta(days=365 * k)
                spring_ref_k = last_date - pd.Timedelta(days=365 * k)

                target_val = find_nearest_in_window(df, target_ref_k, max_days=21)
                spring_val = find_nearest_in_window(df, spring_ref_k, max_days=21)

                if target_val is not None and spring_val is not None and spring_val > 0:
                    multipliers.append(target_val / spring_val)

            if multipliers:
                seasonal_multiplier = float(np.median(multipliers))
                seasonal_multiplier = float(np.clip(seasonal_multiplier, 0.5, 10.0))
                prediction = max(0.0, latest_admission * seasonal_multiplier)
            else:
                # Fallback: parent's method with sqrt shrinkage
                target_ref = target_end_date - pd.Timedelta(days=365)
                target_anchor = find_nearest_parent(df, target_ref, max_days=14)
                if target_anchor is None:
                    target_anchor = float(df["admissions"].median())

                recent_ref = last_date - pd.Timedelta(days=365)
                recent_anchor = find_nearest_parent(df, recent_ref, max_days=14)
                if recent_anchor is None or recent_anchor <= 0:
                    ratio = 1.0
                else:
                    ratio = latest_admission / recent_anchor
                    ratio = float(np.clip(ratio, 0.1, 5.0))

                ratio_shrunk = float(np.sqrt(ratio))
                prediction = max(0.0, target_anchor * ratio_shrunk)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```