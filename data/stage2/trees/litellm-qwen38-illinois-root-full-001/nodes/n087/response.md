

```python
"""
Seasonal anchor with year-over-year ratio adjustment.

Mechanism: For short gaps (<=14 days), use persistence (last observation).
For longer gaps, find the seasonal anchor (value at target_end_date - 364 days,
nearest within 3 days tolerance) and scale it by the ratio of recent current-season
to previous-season levels (computed from the last 3 overlapping paired weeks).
The ratio is clipped to [0.25, 4.0] to prevent extreme adjustments.

Applicability: This approach is designed for long-lag forecasts where the
current season may be systematically stronger or weaker than the previous year.
The ratio adjustment captures year-over-year severity changes that a raw
seasonal anchor would miss. For the control case (gap=203, 2024-04-27=86 vs
2023-04-29=19), the ratio clips to 4.0 giving prediction = 72 * 4.0 = 288.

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
    x_last = date_to_val[last_date]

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

    # Short gap: persistence
    if gap <= 14:
        prediction = max(0.0, x_last)
    else:
        # Long gap: seasonal anchor with ratio adjustment
        # (a) Find seasonal anchor at target_end_date - 364 days
        t364_date = target_end_date - pd.Timedelta(days=364)
        seasonal_anchor = get_value(t364_date)

        if seasonal_anchor is None:
            # No seasonal anchor found, fall back to last observation
            prediction = max(0.0, x_last)
        else:
            # (b) Compute ratio from up to 3 latest paired weeks
            pairs = []
            for d in reversed(all_dates):
                d_364 = d - pd.Timedelta(days=364)
                val_d = date_to_val.get(d, None)
                val_d_364 = get_value(d_364)
                if val_d is not None and val_d_364 is not None and val_d_364 > 0:
                    pairs.append((val_d, val_d_364))
                if len(pairs) >= 3:
                    break

            if not pairs:
                ratio = 1.0
            else:
                mean_current = np.mean([p[0] for p in pairs])
                mean_prev = np.mean([p[1] for p in pairs])
                if mean_prev == 0:
                    ratio = 1.0
                else:
                    ratio = float(mean_current / mean_prev)
                    ratio = float(np.clip(ratio, 0.25, 4.0))

            # (c) prediction = seasonal_anchor * ratio
            prediction = seasonal_anchor * ratio

    # Clamp prediction to >= 0 and ensure finite
    if not np.isfinite(prediction):
        prediction = 0.0
    if prediction < 0.0:
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(prediction)}, f)


if __name__ == "__main__":
    main()
```