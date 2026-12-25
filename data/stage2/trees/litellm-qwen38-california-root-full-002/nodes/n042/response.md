

```python
#!/usr/bin/env python3
"""
Pure Persistence All Origins for weekly California influenza hospital admissions.

Mechanism:
- Read history sorted by date, take the last observed admissions value.
- Use that value directly as the one-week-ahead point forecast.
- Clip to nonnegative and ensure finiteness.

Rationale:
The parent (n020) used a seasonal-analogue blend for long-gap origins
(gap > 28 days), which added ~74.7 MAE per long-lag origin on average.
Pure persistence (ancestor n000) achieved MAE 525.77, which is 14.93
points better than the parent's 540.7. Since the 28 short-gap origins
use identical logic in both, the entire difference is attributable to
the 7 long-lag origins where the blend was applied. Removing the blend
and using the last observation for all 35 origins should reduce MAE
from 540.7 toward ~525.8.

Fallback: If history is empty (n == 0), write prediction 0.0.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    history_path = "./input/history.csv"
    task_path = "./input/task.json"
    output_path = "./working/prediction.json"

    os.makedirs("./working", exist_ok=True)

    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open(task_path, "r") as f:
        task = json.load(f)

    n = len(df)

    if n == 0:
        forecast = 0.0
    else:
        forecast = float(df["admissions"].iloc[-1])

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

    prediction = {"prediction": float(forecast)}
    with open(output_path, "w") as f:
        json.dump(prediction, f)


if __name__ == "__main__":
    main()
```