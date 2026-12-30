"""
Bounded year-over-year ratio prior for long gaps.

Mechanism: For each forecast origin, compute the gap between the last available
observation and the target end date. Use a ratio of recent current-year values
to their previous-year counterparts (up to 3 latest paired dates, nearest within
3 days) to scale the previous-year target value. The ratio is clipped to [0.25, 4]
to bound the forecast. Branching on gap:
- gap <= 21: blend last and seasonal (0.5/0.5)
- 22 <= gap <= 60: blend seasonal and last (0.7/0.3)
- gap > 60: use seasonal directly (or last if prev_target unavailable)
Final forecast is capped to [0, 4*max(1, last, prev_target, seasonal)].

Applicability: Designed to improve MAE on long-gap origins (161-203 days) where
the parent's fallback discards recent year-over-year level information. The ratio
captures the relative scale change between years without requiring a full model.

Deviation: None from the planner direction.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task.json
    task_path = "./input/task.json"
    with open(task_path, "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    history_path = "./input/history.csv"
    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Keep only observations published by issue_date
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    # Handle edge case: empty history
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Build date -> value mapping
    date_to_val = {}
    for _, row in df.iterrows():
        date_to_val[row["date"]] = float(row["admissions"])

    all_dates = df["date"].tolist()
    last_date = all_dates[-1]
    last_val = date_to_val[last_date]

    # Helper: get value at a target date with nearest-within-3-days tolerance
    def get_value(target_date):
        """Get value at target_date, allowing nearest within 3 days."""
        if target_date in date_to_val:
            return date_to_val[target_date]
        best_val = None
        best_dist = 4  # must be <= 3
        for d in all_dates:
            dist = abs((d - target_date).days)
            if dist <= 3 and dist < best_dist:
                best_dist = dist
                best_val = date_to_val[d]
        return best_val

    # Compute gap
    gap = (target_end_date - last_date).days

    # prev_target: value at target_end_date - 364 (nearest within 3 days)
    t364_date = target_end_date - pd.Timedelta(days=364)
    prev_target = get_value(t364_date)

    # Compute ratio_recent: up to 3 latest dates with paired values 364 days earlier
    current_vals = []
    paired_vals = []
    for d in reversed(all_dates):
        if len(current_vals) >= 3:
            break
        paired_date = d - pd.Timedelta(days=364)
        paired_val = get_value(paired_date)
        if paired_val is not None:
            current_vals.append(date_to_val[d])
            paired_vals.append(paired_val)

    if current_vals and paired_vals and sum(paired_vals) > 0:
        ratio_recent = (sum(current_vals) / len(current_vals)) / (
            sum(paired_vals) / len(paired_vals)
        )
    else:
        ratio_recent = 1.0

    # Clip ratio to [0.25, 4]
    ratio_recent = max(0.25, min(4.0, ratio_recent))

    # Compute seasonal
    if prev_target is not None:
        seasonal = prev_target * ratio_recent
    else:
        seasonal = last_val

    # Branch on gap
    if gap <= 21:
        forecast = 0.5 * last_val + 0.5 * seasonal
    elif gap <= 60:
        forecast = 0.7 * seasonal + 0.3 * last_val
    else:
        if prev_target is not None:
            forecast = seasonal
        else:
            forecast = last_val

    # Cap forecast to [0, 4*max(1, last, prev_target if available else 0, seasonal if available else 0)]
    cap_candidates = [1.0, last_val]
    if prev_target is not None:
        cap_candidates.append(prev_target)
    cap_candidates.append(seasonal)
    cap = 4.0 * max(cap_candidates)
    forecast = max(0.0, min(forecast, cap))

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(forecast)}, f)


if __name__ == "__main__":
    main()
