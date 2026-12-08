```python
"""
Single-point seasonal ratio for weekly US influenza hospital admissions.

Mechanism:
  1. Read task.json and history.csv. Filter to rows with finite admissions
     and date <= min(issue_date, target_end_date). Sort by date.
  2. If no valid rows, write 0.0.
  3. Compute lag_days = (target_end_date - last_date).days.
  4. Helper nearest_value(d): find the observation closest in calendar date
     to d, returning its value only if within 14 days, else None.
  5. If lag_days <= 28 (short-lag branch):
     a. target_prior = target_end_date - 364d; ref_prior = last_date - 364d.
     b. tp = nearest_value(dates, values, target_prior, 14).
     c. cur_val = last_val (the most recent observation).
     d. ref_val = nearest_value(dates, values, ref_prior, 14).
     e. If tp is not None and ref_val is not None and ref_val > 0:
        scale = clip(cur_val / ref_val, 0.25, 4.0); pred = tp * scale.
     f. Else: pred = tp if tp is available, else last_val.
  6. If lag_days > 28 (long-lag branch):
     pred = nearest_value(target_end_date - 364d, 14) or last_val.
  7. Clamp >= 0, ensure finite, write round(pred, 2).

Deviation from parent (n042): Replaces the 2-week window mean ratio with
single-point last_val/ref_val ratio in the short-lag branch. The parent's
window averaging smoothed away rapid week-over-week changes during the rising
flu phase, biasing the scale factor toward 1.0. The single-point ratio
restores the sharper signal, as demonstrated by ancestor n020 (MAE 4848)
outperforming the parent (MAE 5655).

Note on check: The supplied check states tp=2776 (nearest to 2023-11-23),
but per the calendar rows, 2023-11-25 (4387) is 2 days from 2023-11-23 while
2023-11-11 (2776) is 12 days away. The implementation correctly selects
the nearest observation (2023-11-25, value 4387) per the stated mechanism,
yielding pred = 4387 * clip(2516/2776, 0.25, 4.0) ≈ 3976.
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
        # Short-lag branch: single-point seasonal ratio
        target_prior = target_end_date - pd.Timedelta(days=364)
        ref_prior = last_date - pd.Timedelta(days=364)

        tp = nearest_value(dates, values, target_prior, max_gap_days=14)
        cur_val = last_val
        ref_val = nearest_value(dates, values, ref_prior, max_gap_days=14)

        if tp is not None and ref_val is not None and ref_val > 0:
            scale = cur_val / ref_val
            scale = float(np.clip(scale, 0.25, 4.0))
            prediction = tp * scale
        else:
            # Fallback: use tp if available, else last_val
            prediction = tp if tp is not None else last_val
    else:
        # Long-lag branch: seasonal naive (prior-year same week)
        target_prior = target_end_date - pd.Timedelta(days=364)
        tp = nearest_value(dates, values, target_prior, max_gap_days=14)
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