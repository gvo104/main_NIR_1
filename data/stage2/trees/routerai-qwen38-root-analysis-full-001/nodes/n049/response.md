```python
#!/usr/bin/env python3
"""
Exact annual analogue long-lag forecast for weekly US influenza hospital admissions.

Mechanism:
- Short-lag regime (target_lag_days <= 14): Persistence - use the last observed value.
- Long-lag regime (target_lag_days > 14): Find the single history row closest to
  anchor = target_end_date - 364 days. Predict that row's admissions value.

  Rationale: The parent's weighted multi-point approach (blending up to 3 nearby
  rows with inverse-distance weights) did not improve overall MAE (6237.83 vs
  n004's 6235.57). For long-lag origins where the exact anchor row is available
  in history, a single analogue avoids mixing in off-target weeks that may belong
  to a different phase of the seasonal cycle. This is a refinement of the parent's
  long-lag estimate motivated by the availability of an exact anchor.

Fallbacks:
- 0 rows: predict 0.0
- 1 row: predict that value
- Selected value is missing or nonfinite: median of all admissions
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

    n_rows = len(df)

    if n_rows == 0:
        prediction = 0.0
    elif n_rows == 1:
        prediction = float(df["admissions"].iloc[0])
    else:
        last_observed_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_observed_date).days

        if target_lag_days <= 14:
            # Short-lag: persistence
            prediction = float(df["admissions"].iloc[-1])
        else:
            # Long-lag: single closest annual analogue
            anchor = target_end_date - pd.Timedelta(days=364)

            date_diffs = (df["date"] - anchor).abs()
            idx = date_diffs.idxmin()
            selected_value = df.loc[idx, "admissions"]

            if pd.isna(selected_value) or not np.isfinite(float(selected_value)):
                prediction = float(df["admissions"].median())
            else:
                prediction = float(selected_value)

    # Ensure finite and nonnegative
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