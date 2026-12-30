

```python
"""
Pure persistence (last observation) for one-week-ahead Florida flu admissions.

Mechanism:
- The last observed admissions value in history.csv is used directly as the
  point forecast for target_end_date. This is the simplest possible predictor
  and, per the ancestor path evidence (n000 MAE 407.74), outperforms all
  variants that blend in seasonal analogues or weighted averages.

Applicability:
- Works for any target_lag_days (short or long). When the last observation is
  close to the target (short lag), persistence is a natural one-step-ahead
  forecast. When the lag is long, persistence still provides a reasonable
  baseline that avoids the bias introduced by mismatched seasonal analogues.

Deviations from parent:
- Removed the recency-weighted 3-week average (short-lag branch) and the
  damped seasonal blend (long-lag branch). Both were shown to increase MAE
  relative to pure persistence.

Fallbacks:
- If history.csv is empty or has no valid rows, prediction is 0.0.
- If the last admissions value is not finite or is negative, prediction is 0.0.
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

    if n_rows == 0:
        prediction = 0.0
    else:
        prediction = float(df["admissions"].iloc[-1])

    # Safety: ensure prediction is finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```