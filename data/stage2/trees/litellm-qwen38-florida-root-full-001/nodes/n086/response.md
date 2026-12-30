

```python
"""
Pure persistence for all origins: weekly Florida influenza hospital admissions forecasting.

Mechanism:
  1. Read ./input/history.csv (columns: date, admissions) and ./input/task.json.
  2. Parse dates, sort by date ascending.
  3. If df is empty, write {"prediction": 0.0} and return.
  4. Set prediction = float(last row's admissions).
  5. If prediction is not finite or < 0, set to 0.0.
  6. Write {"prediction": prediction} to ./working/prediction.json.

No seasonal lookup, no lag computation, no branching. The single rule is:
forecast = most recent observed admissions.

Rationale:
  The parent (MAE 416.54) uses a seasonal median branch for long-lag origins (lag > 28 days).
  Pure persistence (n000, MAE 407.74) outperforms the parent by 8.8 points. The seasonal
  branch is the sole difference and it is harmful on all 7 long-lag origins. Removing it
  and using the last observed value for all origins is expected to recover MAE to ~407.74.

Control trace (issue_date=2024-11-06, target_end_date=2024-11-16):
  - Last row: 2024-04-27, admissions=266
  - prediction = 266.0
"""

import json
import os
import pandas as pd
import numpy as np


def main():
    # Read inputs
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open("./input/task.json") as f:
        task = json.load(f)

    # If no rows, write 0
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Pure persistence: use the most recent observed value
    prediction = float(df.iloc[-1]["admissions"])

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```