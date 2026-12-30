

```python
"""
Multi-week seasonal window analogue for weekly Florida influenza hospital admissions.

Mechanism:
1. Compute the lag: lag_days = (target_end_date - last_obs_date).days
2. Compute persistence: the last observed admissions value.
3. Compute the annual analogue date: target_end_date - 364 days (preserving day-of-week).
4. Find all rows in history with |date - analogue_date| <= 14 days.
   - If 2 or more rows found: analogue_value = mean of their admissions.
   - If exactly 1 row found: analogue_value = that row's admissions.
   - If 0 rows within 14 days but some within 21 days: use the closest row (parent behavior).
   - If 0 rows within 21 days: fallback to persistence.
5. Blend based on lag:
   - Short lag (<= 28 days): 0.7 * persistence + 0.3 * analogue
   - Long lag (> 28 days): 0.3 * persistence + 0.7 * analogue
6. Clip to 0.0, check finiteness.

Rationale: Averaging 2-3 weeks around the analogue date reduces single-week noise
in the seasonal reference, producing a more stable analogue estimate. This is
most impactful for short-lag origins where the analogue contributes 30% of the
prediction and the closest single point may be an outlier relative to neighbors.

No material deviation from the assigned direction.
"""

import json
import os
import numpy as np
import pandas as pd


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

    # Step 4: Find all rows within 14 days of analogue_date
    date_diffs = (df["date"] - analogue_date).abs()
    within_14 = date_diffs <= pd.Timedelta(days=14)
    window_14_indices = df.index[within_14].tolist()

    if len(window_14_indices) >= 1:
        # Use mean of all rows within the 14-day window
        analogue_value = float(df.loc[window_14_indices, "admissions"].mean())
    else:
        # No rows within 14 days; check within 21 days (parent fallback)
        within_21 = date_diffs <= pd.Timedelta(days=21)
        window_21_indices = df.index[within_21].tolist()

        if len(window_21_indices) == 0:
            # No row close enough, use persistence
            prediction = persistence
            prediction = max(0.0, prediction)
            if not np.isfinite(prediction):
                prediction = 0.0
            os.makedirs("./working", exist_ok=True)
            with open("./working/prediction.json", "w") as f:
                json.dump({"prediction": prediction}, f)
            return
        else:
            # Use the closest row within 21 days (same as parent)
            min_diff_idx = int(date_diffs.idxmin())
            analogue_value = float(df.loc[min_diff_idx, "admissions"])

    # Step 5: Blend based on lag
    if lag_days <= 28:
        prediction = 0.7 * persistence + 0.3 * analogue_value
    else:
        prediction = 0.3 * persistence + 0.7 * analogue_value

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