

```python
"""
Peak-ratio seasonal anchor for long gaps.

Mechanism: For gap > 60 days, instead of using a ratio of recent spring values to
previous-year spring values (which conflates end-of-flu and start-of-flu dynamics),
we compute a peak-to-peak ratio across full seasons. The most recent complete season
window (52 weeks before last_date) is compared to the previous season window
(52-104 weeks before last_date). The ratio of their peaks, clipped to [0.5, 2.0],
scales the previous-year target value (prev_target at target_end_date - 364 days).

For gap <= 60, we retain the parent's blending logic:
- gap <= 21: 0.5 * last_val + 0.5 * seasonal
- 22 <= gap <= 60: 0.7 * seasonal + 0.3 * last_val

Applicability: Designed to improve MAE on long-gap origins (61-203 days) where
the parent's spring-to-spring ratio is miscalibrated for late-November targets.
The peak-to-peak ratio better captures year-over-year intensity change in a
comparable seasonal context.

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

    # Fallback: if history < 10 rows, output last_val
    if len(df) < 10:
        last_val = float(df["admissions"].iloc[-1])
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": float(last_val)}, f)
        return

    # Build arrays for efficient access
    all_dates = df["date"].values  # numpy array of datetime64
    all_vals = df["admissions"].astype(float).values
    last_date = all_dates[-1]
    last_val = float(all_vals[-1])

    # Helper: get value at a target date with nearest-within-3-days tolerance
    def get_value(target_date):
        """Get value at target_date, allowing nearest within 3 days."""
        target_ts = pd.Timestamp(target_date)
        # Check exact match first
        for i in range(len(all_dates)):
            if pd.Timestamp(all_dates[i]) == target_ts:
                return float(all_vals[i])
        # Find nearest within 3 days
        best_val = None
        best_dist = 4  # must be <= 3
        for i in range(len(all_dates)):
            dist = abs((pd.Timestamp(all_dates[i]) - target_ts).days)
            if dist <= 3 and dist < best_dist:
                best_dist = dist
                best_val = float(all_vals[i])
        return best_val

    # Compute gap
    gap = (target_end_date - pd.Timestamp(last_date)).days

    # prev_target: value at target_end_date - 364 (nearest within 3 days)
    t364_date = target_end_date - pd.Timedelta(days=364)
    prev_target = get_value(t364_date)

    if gap > 60:
        # Peak-ratio seasonal anchor for long gaps
        if prev_target is None:
            forecast = last_val
        else:
            # (b) Most recent complete season window: from last_date going back 52 weeks
            season_current_start = pd.Timestamp(last_date) - pd.Timedelta(weeks=52)
            # (c) Previous season window: 52-104 weeks before last_date
            season_prev_start = pd.Timestamp(last_date) - pd.Timedelta(weeks=104)
            season_prev_end = pd.Timestamp(last_date) - pd.Timedelta(weeks=52)

            # Find peak in current season window [season_current_start, last_date]
            peak_current = None
            peak_prev = None
            for i in range(len(all_dates)):
                d = pd.Timestamp(all_dates[i])
                v = float(all_vals[i])
                # Current season window
                if season_current_start <= d <= pd.Timestamp(last_date):
                    if peak_current is None or v > peak_current:
                        peak_current = v
                # Previous season window
                if season_prev_start <= d <= season_prev_end:
                    if peak_prev is None or v > peak_prev:
                        peak_prev = v

            # (d) Compute ratio
            if peak_current is not None and peak_prev is not None and peak_prev > 0:
                ratio = peak_current / peak_prev
                ratio = max(0.5, min(2.0, ratio))
            else:
                ratio = 1.0

            # (e) forecast = prev_target * ratio
            forecast = prev_target * ratio

            # (f) Cap to [0, 3 * max(1, prev_target, last_val)]
            cap = 3.0 * max(1.0, prev_target, last_val)
            forecast = max(0.0, min(forecast, cap))
    else:
        # Parent's existing logic for gap <= 60
        # Compute ratio_recent: up to 3 latest dates with paired values 364 days earlier
        current_vals = []
        paired_vals = []
        for i in range(len(all_dates) - 1, -1, -1):
            if len(current_vals) >= 3:
                break
            d = pd.Timestamp(all_dates[i])
            paired_date = d - pd.Timedelta(days=364)
            paired_val = get_value(paired_date)
            if paired_val is not None:
                current_vals.append(float(all_vals[i]))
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
        else:  # 22 <= gap <= 60
            forecast = 0.7 * seasonal + 0.3 * last_val

        # Cap forecast
        cap_candidates = [1.0, last_val]
        if prev_target is not None:
            cap_candidates.append(prev_target)
        cap_candidates.append(seasonal)
        cap = 4.0 * max(cap_candidates)
        forecast = max(0.0, min(forecast, cap))

    # Ensure finite and nonnegative
    if not np.isfinite(forecast) or forecast < 0:
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(forecast)}, f)


if __name__ == "__main__":
    main()
```