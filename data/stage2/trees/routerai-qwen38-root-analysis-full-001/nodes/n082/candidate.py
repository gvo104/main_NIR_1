"""
Smoothed level-adjusted seasonal naive for weekly US influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json. Parse target_end_date.
  2. If history is empty, write prediction 0.
  3. Compute last_date, last_val from the final row.
  4. Compute t52_target = target_end_date - 364 days. Find the 4 observations
     nearest to t52_target (within ±21 days); take their mean as S_target.
     If fewer than 2 found, use single nearest within 14 days; if none, S_target = None.
  5. Compute t52_last = last_date - 364 days. Find the 4 observations
     nearest to t52_last (within ±21 days); take their mean as S_last.
     If fewer than 2 found, use single nearest within 14 days; if none, S_last = None.
  6. Compute lag_days = (target_end_date - last_date).days, clamped to [0, 400].
  7. If S_target is not None and S_last is not None and S_last >= 50:
     level_ratio = S_target / S_last; pred = last_val * level_ratio.
  8. Else if S_target is not None: pred = S_target (plain seasonal naive).
  9. Else: pred = last_val (no seasonal information available).
  10. Clamp pred to [0, 50000]. Write to ./working/prediction.json.

Rationale: The parent uses a single noisy observation in the denominator of the
seasonal ratio (y52_target / y52_last). Replacing it with a smoothed 4-week mean
level ratio (S_target / S_last) reduces variance in the scaling factor, especially
when last year's values are low (denominator < 500) where a single noisy point can
swing the ratio by 20-50%. This should reduce MAE on short-lag origins where the
seasonal transition creates low-denominator instability.

Deviation from step 9 in instructions: The instruction formula
"(1-weight)*last_val + weight*last_val" simplifies to last_val, which is the
correct "no information" fallback. Implemented as pred = last_val directly.
"""

import json
import os
import math
import numpy as np
import pandas as pd


def find_smoothed_value(
    dates, values, target_date, n_obs=4, max_days=21, fallback_days=14
):
    """
    Find the mean of up to n_obs observations nearest to target_date within max_days.

    Returns:
        float mean of selected observations, or None if insufficient data.
    """
    n = len(dates)
    if n == 0:
        return None

    target_ts = pd.Timestamp(target_date)
    diffs = (dates - target_ts).dt.days.abs().values

    # Find indices within max_days
    mask = diffs <= max_days
    candidate_indices = np.where(mask)[0]

    if len(candidate_indices) >= 2:
        # Sort by distance and take top n_obs
        sorted_idx = candidate_indices[np.argsort(diffs[candidate_indices])]
        top_indices = sorted_idx[:n_obs]
        return float(np.mean(values[top_indices]))
    elif len(candidate_indices) == 1:
        # Fewer than 2 found; use single nearest within fallback_days
        idx = int(candidate_indices[0])
        if diffs[idx] <= fallback_days:
            return float(values[idx])
        return None
    else:
        # No observations within max_days; try nearest within fallback_days
        min_idx = int(np.argmin(diffs))
        if diffs[min_idx] <= fallback_days:
            return float(values[min_idx])
        return None


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    if n == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    dates = pd.DatetimeIndex(df["date"].values)
    values = df["admissions"].values.astype(float)

    last_date = dates[-1]
    last_val = float(values[-1])

    # Step 4: Smoothed seasonal value at target time
    t52_target = target_end_date - pd.Timedelta(days=364)
    S_target = find_smoothed_value(
        dates, values, t52_target, n_obs=4, max_days=21, fallback_days=14
    )

    # Step 5: Smoothed seasonal value at last observation time
    t52_last = last_date - pd.Timedelta(days=364)
    S_last = find_smoothed_value(
        dates, values, t52_last, n_obs=4, max_days=21, fallback_days=14
    )

    # Step 6: Compute lag_days
    lag_days = (target_end_date - last_date).days
    if not math.isfinite(lag_days) or lag_days < 0:
        lag_days = task.get("target_lag_days", 14)
    lag_days = max(0, min(400, int(lag_days)))

    # Step 7-9: Compute prediction
    if S_target is not None and S_last is not None and S_last >= 50.0:
        # Smoothed level-adjusted seasonal naive
        level_ratio = S_target / S_last
        pred = last_val * level_ratio
    elif S_target is not None:
        # Plain seasonal naive fallback
        pred = S_target
    else:
        # No seasonal information; use last value
        pred = last_val

    # Step 10: Clamp
    if not math.isfinite(pred) or pred < 0:
        pred = 0.0
    if pred > 50000.0:
        pred = 50000.0

    # Write prediction
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(pred)}, f)


if __name__ == "__main__":
    main()
