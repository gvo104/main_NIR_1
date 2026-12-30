

```python
"""
Seasonal ratio scaling for short-lag origins for weekly Florida influenza hospital admissions.

Mechanism:
- Compute gap = (target_end_date - last_observation_date).days
- If gap <= 60 (short lag):
  - Compute last_year_last_target = last_date - 364 days
  - Find the row in history whose date is closest to last_year_last_target;
    if within 14 days, call its value ly_last, else fallback to pure persistence.
  - Compute last_year_target = target_end_date - 364 days
  - Find the row closest to last_year_target; if within 14 days, call its value ly_target,
    else fallback to pure persistence.
  - If ly_last > 0: ratio = last_value / ly_last; prediction = ly_target * ratio
  - If ly_last == 0: prediction = last_value (avoid division by zero)
  - Clamp prediction to >= 0
- If gap > 60 (long lag):
  - Find annual analogue: closest observation to (target_end_date - 364 days)
  - If no observation within 14 days, use median of all admissions
  - prediction = 0.3 * last_value + 0.7 * analogue_value
  - Clamp to >= 0

Rationale: For short-lag origins where the flu season is in progress, the seasonal ratio
method captures both the current season's intensity (via the ratio of current last value
to the same week last year) and the seasonal shape (via last year's target value). This
is expected to improve over pure persistence which discards all seasonal context.

Deviation from parent: The parent used pure persistence for short-lag origins. This
implementation replaces that with the seasonal ratio scaling method while keeping the
parent's long-lag logic unchanged.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback: if no history rows, output 0.0
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Get last observation
    last_date = df.iloc[-1]["date"]
    last_value = float(df.iloc[-1]["admissions"])

    # Compute gap in calendar days
    gap = (target_end_date - last_date).days

    if gap <= 60:
        # Short lag: seasonal ratio scaling
        # Step 1: Find last year's value at the same position as our last observation
        last_year_last_target = last_date - pd.Timedelta(days=364)
        date_diffs_1 = (df["date"] - last_year_last_target).abs()
        idx_1 = date_diffs_1.idxmin()
        min_diff_days_1 = date_diffs_1[idx_1].days

        if min_diff_days_1 > 14:
            # Fallback to pure persistence
            prediction = last_value
            prediction = max(0.0, float(prediction))
            os.makedirs("./working", exist_ok=True)
            with open("./working/prediction.json", "w") as f:
                json.dump({"prediction": prediction}, f)
            return

        ly_last = float(df.iloc[idx_1]["admissions"])

        # Step 2: Find last year's value at the target date
        last_year_target = target_end_date - pd.Timedelta(days=364)
        date_diffs_2 = (df["date"] - last_year_target).abs()
        idx_2 = date_diffs_2.idxmin()
        min_diff_days_2 = date_diffs_2[idx_2].days

        if min_diff_days_2 > 14:
            # Fallback to pure persistence
            prediction = last_value
            prediction = max(0.0, float(prediction))
            os.makedirs("./working", exist_ok=True)
            with open("./working/prediction.json", "w") as f:
                json.dump({"prediction": prediction}, f)
            return

        ly_target = float(df.iloc[idx_2]["admissions"])

        # Step 3: Compute ratio and prediction
        if ly_last > 0:
            ratio = last_value / ly_last
            prediction = ly_target * ratio
        else:
            # Avoid division by zero
            prediction = last_value

        prediction = max(0.0, float(prediction))
    else:
        # Long lag: blend last value with annual analogue (30/70)
        analogue_target = target_end_date - pd.Timedelta(days=364)

        date_diffs = (df["date"] - analogue_target).abs()
        idx = date_diffs.idxmin()
        min_diff_days = date_diffs[idx].days

        if min_diff_days <= 14:
            analogue_value = float(df.iloc[idx]["admissions"])
        else:
            analogue_value = float(np.median(df["admissions"].values))

        prediction = 0.3 * last_value + 0.7 * analogue_value
        prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```