

```python
#!/usr/bin/env python3
"""
Median multi-week YoY ratio for fresh origins with center-weighted seasonal anchor.

Mechanism:
1. Read task.json and history.csv.
2. Compute target_last_year = target_end_date - 364 days.
3. Compute anchor_val using center-weighted average of up to 5 rows within 28 days of target_last_year.
4. Compute lag_days = (target_end_date - latest_date).days.
5. If lag_days > 28 (stale): prediction = anchor_val (or latest_val if None).
6. If lag_days <= 28 (fresh):
   a. For each of the last 4 rows (from latest going back), compute:
      - yoy_date = row_date - 364 days
      - Find closest history row to yoy_date within 28 days
      - If found and its admissions > 0: ratio_i = row_admissions / yoy_admissions
      - Otherwise skip that week
   b. If 2+ valid ratios: median_ratio = median of collected ratios, clipped [0.25, 4.0]
      prediction = base * median_ratio where base = anchor_val if not None else latest_val
   c. If fewer than 2 valid ratios: fall back to parent's single-week ratio
      (latest_val / its YoY counterpart, clipped [0.25, 4.0])
7. Clamp to finite nonnegative. Write prediction.json.

Deviation from parent: Replaces the single-week YoY ratio in the fresh case with
the median of up to 4 weekly YoY ratios, reducing variance in the intensity estimate
during season onset when individual weekly counts are small and volatile (e.g., 0, 5, 7).
This leads to more stable predictions on the 28 fresh origins that dominate the MAE.
"""

import json
import os
import math

import pandas as pd
import numpy as np


def compute_weighted_anchor(df, target_last_year, window_days=28):
    """Compute weighted average of up to 5 rows closest to target_last_year within window.

    Returns None if no rows exist within the window.
    Returns the single value if only one row exists.
    """
    mask = (df["date"] - target_last_year).abs() <= pd.Timedelta(days=window_days)
    candidates = df[mask].copy()

    if len(candidates) == 0:
        return None

    if len(candidates) == 1:
        return float(candidates["admissions"].iloc[0])

    # Sort by absolute distance to target_last_year (closest first)
    candidates["dist"] = (candidates["date"] - target_last_year).abs()
    candidates = candidates.sort_values("dist").reset_index(drop=True)

    # Take up to 5 closest
    candidates = candidates.head(5)
    n_sel = len(candidates)

    # Assign weights: closest gets highest weight
    if n_sel == 5:
        weights = [3, 2, 2, 1, 1]
    elif n_sel == 4:
        weights = [3, 2, 2, 1]
    elif n_sel == 3:
        weights = [3, 2, 1]
    else:  # n_sel == 2
        weights = [2, 1]

    total_weight = sum(weights)
    anchor_val = (
        sum(w * v for w, v in zip(weights, candidates["admissions"].values))
        / total_weight
    )
    return float(anchor_val)


def find_closest_yoy_value(df, yoy_date, window_days=28):
    """Find the admissions value of the closest history row to yoy_date within window_days.

    Returns None if no row exists within the window.
    """
    diffs = (df["date"] - yoy_date).abs()
    idx = diffs.idxmin()
    if diffs.iloc[idx].days <= window_days:
        return float(df["admissions"].iloc[idx])
    return None


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        # Treat non-finite admissions as 0
        df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce").fillna(0)

        latest_date = df["date"].iloc[-1]
        latest_val = float(df["admissions"].iloc[-1])

        # lag_days: how far the latest observation is from target
        lag_days = (target_end_date - latest_date).days
        if lag_days < 0:
            lag_days = 0

        # Compute center-weighted anchor
        target_last_year = target_end_date - pd.Timedelta(days=364)
        anchor_val = compute_weighted_anchor(df, target_last_year, window_days=28)

        if lag_days > 28:
            # Stale: use unadjusted anchor
            if anchor_val is not None:
                prediction = anchor_val
            else:
                prediction = latest_val
        else:
            # Fresh: use median of up to 4 weekly YoY ratios
            base = anchor_val if anchor_val is not None else latest_val
            ratios = []

            # Take last 4 rows (from latest going back)
            last_4 = df.iloc[-4:] if n >= 4 else df

            for _, row in last_4.iterrows():
                row_date = row["date"]
                row_admissions = float(row["admissions"])
                yoy_date = row_date - pd.Timedelta(days=364)
                yoy_val = find_closest_yoy_value(df, yoy_date, window_days=28)
                if yoy_val is not None and yoy_val > 0:
                    ratios.append(row_admissions / yoy_val)

            if len(ratios) >= 2:
                # Use median of the collected ratios
                median_ratio = float(np.median(ratios))
                median_ratio = max(0.25, min(4.0, median_ratio))
                prediction = base * median_ratio
            else:
                # Fewer than 2 valid ratios: fall back to parent's single-week ratio
                latest_last_year = latest_date - pd.Timedelta(days=364)
                diffs2 = (df["date"] - latest_last_year).abs()
                idx_denom = diffs2.idxmin()
                min_diff2_days = diffs2.iloc[idx_denom].days

                if min_diff2_days <= 28:
                    denom = float(df["admissions"].iloc[idx_denom])
                else:
                    denom = 0.0

                if denom > 0:
                    ratio = latest_val / denom
                    ratio = max(0.25, min(4.0, ratio))
                    prediction = base * ratio
                else:
                    # No valid denominator: use base
                    prediction = base

    # Clamp to finite nonnegative
    if not math.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```