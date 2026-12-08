```python
"""
Clipped seasonal-ratio long-lag forecast for weekly US influenza hospital admissions.

Mechanism:
  1. Read task.json and history.csv. Filter to rows with finite admissions
     and date <= min(issue_date, target_end_date). Sort by date.
  2. If no valid rows, write 0.0.
  3. Compute lag_days = (target_end_date - last_date).days.
  4. Helper nearest_value(d): find the observation closest in calendar date
     to d, returning its value only if within 14 days, else None.
  5. Helper window_mean(dates, values, center_date, window=2, max_gap_days=14):
     find the `window` observations closest to center_date (within max_gap_days),
     return their mean; if fewer than 1 found, return None.
  6. If lag_days <= 28 (short-lag branch):
     a. target_prior = target_end_date - 364d; ref_prior = last_date - 364d.
     b. tp = nearest_value(dates, values, target_prior, 14).
     c. cur_mean = window_mean(dates, values, last_date, window=2).
     d. ref_mean = window_mean(dates, values, ref_prior, window=2).
     e. If tp, cur_mean, ref_mean all valid and ref_mean > 0:
        scale = clip(cur_mean / ref_mean, 0.25, 4.0); pred = tp * scale.
     f. Else: fall back to single-point ratio (last_val / rp),
        or tp alone if rp unavailable, or last_val if tp unavailable.
  7. If lag_days > 28 (long-lag branch):
     a. target_prior = target_end_date - 364d; ref_prior = last_date - 364d.
     b. tp = nearest_value(dates, values, target_prior, 14).
     c. rp = nearest_value(dates, values, ref_prior, 14).
     d. If tp is not None and rp is not None and rp > 0:
        ratio = clip(last_val / rp, 0.6, 1.8); pred = tp * ratio.
     e. Else: pred = tp if tp is not None else last_val.
  8. Clamp >= 0, ensure finite, write round(pred, 2).

Rationale: For the 7 long-lag origins (161-203 day gap), the parent discards
all current-level information and outputs the prior-year target value directly.
Incorporating the current-to-prior-year level ratio, clipped to [0.6, 1.8],
captures whether the current season is running above or below last year while
bounding the extrapolation risk over a ~29-week horizon.

Deviation from parent: Replaces the long-lag branch's simple seasonal-naive
(tp alone) with a clipped ratio adjustment (tp * clip(last_val/rp, 0.6, 1.8))
that accounts for the current season's relative intensity versus the prior year.
"""

import json
import os
import numpy as np
import pandas as pd


def nearest_value(dates, values, target_date, max_gap_days=14):
    """Find the value closest in calendar date to target_date.
    Returns the value if within max_gap_days, else None."""
    if len(dates) == 0:
        return None

    dt_array = np.array(dates, dtype="datetime64[ns]")
    target = np.datetime64(target_date)

    idx = np.searchsorted(dt_array, target)

    candidates = []
    if idx > 0:
        candidates.append(idx - 1)
    if idx < len(dt_array):
        candidates.append(idx)

    if not candidates:
        return None

    best_idx = min(candidates, key=lambda i: abs(dt_array[i] - target))

    gap_days = abs(dt_array[best_idx] - target) / np.timedelta64(1, "D")

    if gap_days <= max_gap_days:
        return values[best_idx]
    return None


def window_mean(dates, values, center_date, window=2, max_gap_days=14):
    """Find the `window` observations closest to center_date (within max_gap_days),
    return their mean. If fewer than 1 found, return None."""
    if len(dates) == 0:
        return None

    dt_array = np.array(dates, dtype="datetime64[ns]")
    center = np.datetime64(center_date)

    gaps = np.abs(dt_array - center) / np.timedelta64(1, "D")

    valid_mask = gaps <= max_gap_days
    if not valid_mask.any():
        return None

    valid_indices = np.where(valid_mask)[0]
    valid_gaps = gaps[valid_indices]
    valid_values = np.array(values, dtype=float)[valid_indices]

    order = np.argsort(valid_gaps)
    selected = order[:window]

    return float(np.mean(valid_values[selected]))


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = task.get("issue_date")
    if issue_date is not None:
        issue_date = pd.Timestamp(issue_date)

    # Upper bound for filtering: observations published by issue_date
    upper_bound = (
        min(issue_date, target_end_date) if issue_date is not None else target_end_date
    )

    # Read and filter history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce")
    df = df[df["admissions"].notna()]
    df = df[df["date"] <= upper_bound]
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    dates = df["date"].tolist()
    values = df["admissions"].astype(float).tolist()
    n = len(values)

    last_date = dates[-1]
    last_val = values[-1]
    lag_days = (target_end_date - last_date).days

    prediction = None

    if lag_days <= 28:
        # Short-lag branch: multi-week window seasonal ratio
        target_prior = target_end_date - pd.Timedelta(days=364)
        ref_prior = last_date - pd.Timedelta(days=364)

        tp = nearest_value(dates, values, target_prior, max_gap_days=14)
        cur_mean = window_mean(dates, values, last_date, window=2, max_gap_days=14)
        ref_mean = window_mean(dates, values, ref_prior, window=2, max_gap_days=14)

        if (
            tp is not None
            and cur_mean is not None
            and ref_mean is not None
            and ref_mean > 0
        ):
            scale = cur_mean / ref_mean
            scale = float(np.clip(scale, 0.25, 4.0))
            prediction = tp * scale
        else:
            # Fallback: single-point ratio
            rp = nearest_value(dates, values, ref_prior, max_gap_days=14)
            if tp is not None and rp is not None and rp > 0 and np.isfinite(last_val):
                scale = last_val / rp
                scale = float(np.clip(scale, 0.25, 4.0))
                prediction = tp * scale
            else:
                prediction = tp if tp is not None else last_val
    else:
        # Long-lag branch: clipped seasonal-ratio forecast
        target_prior = target_end_date - pd.Timedelta(days=364)
        ref_prior = last_date - pd.Timedelta(days=364)

        tp = nearest_value(dates, values, target_prior, max_gap_days=14)
        rp = nearest_value(dates, values, ref_prior, max_gap_days=14)

        if tp is not None and rp is not None and rp > 0:
            ratio = last_val / rp
            ratio = float(np.clip(ratio, 0.6, 1.8))
            prediction = tp * ratio
        else:
            prediction = tp if tp is not None else last_val

    # Final validation and clamping
    if prediction is None or not np.isfinite(prediction) or prediction < 0:
        if np.isfinite(last_val) and last_val >= 0:
            prediction = last_val
        else:
            prediction = 0.0

    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": round(prediction, 2)}, f)


if __name__ == "__main__":
    main()
```