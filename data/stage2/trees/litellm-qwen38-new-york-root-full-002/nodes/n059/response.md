

```python
"""
Long-lag: nearest observation to 364-day anchor.

Mechanism:
- Read ./input/task.json for issue_date and target_end_date.
- Read ./input/history.csv, parse dates, keep rows with date <= issue_date, sort by date.
- If no rows remain, prediction = 0.
- Compute lag_days = (target_end_date - last_observed_date).days.
- Short-lag (lag_days <= 60): prediction = last observed admissions value (persistence).
- Long-lag (lag_days > 60): anchor = target_end_date - 364 days.
  Find the single observation with minimum |date - anchor|.
  If minimum distance <= 56 days, prediction = that observation's admissions.
  If no observation within 56 days, fallback to median of all admissions.
- Final clamp to >= 0, replace non-finite with 0.

Deviation from parent: Instead of taking the median of all observations within a
±14-day window around the 364-day anchor, this implementation selects the single
observation closest to the anchor. This avoids dilution when multiple observations
at varying distances fall in the window, which introduced a small systematic bias
on the 7 long-lag origins (n013 nearest scored MAE 349.74 vs parent's 350.06).
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.to_datetime(task["issue_date"])
    target_end_date = pd.to_datetime(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Keep only rows with date <= issue_date
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        dates = df["date"]
        values = df["admissions"].values.astype(float)
        last_date = dates.iloc[-1]
        last_val = float(values[-1])

        lag_days = (target_end_date - last_date).days

        if lag_days <= 60:
            # SHORT-LAG: persistence (most recent released week)
            prediction = last_val
        else:
            # LONG-LAG: nearest observation to 364-day anchor
            anchor = target_end_date - pd.Timedelta(days=364)
            date_diff = (dates - anchor).abs()

            # Find the index of the row with minimum distance to anchor
            min_idx = date_diff.idxmin()
            min_dist_days = date_diff.loc[min_idx].days

            if min_dist_days <= 56:
                # Use the single closest observation
                prediction = float(df.loc[min_idx, "admissions"])
            else:
                # Fallback: median of all admissions
                prediction = float(np.median(values))

    # Clamp to nonnegative and ensure finite
    prediction = float(prediction)
    if not np.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```