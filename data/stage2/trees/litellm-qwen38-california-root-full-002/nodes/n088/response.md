

```python
#!/usr/bin/env python3
"""
Pure Persistence for All Origins - weekly California influenza hospital
admissions forecasting.

Mechanism:
- Read history.csv, sort by date, and output the last observation's
  admissions value as the forecast for every origin regardless of the
  calendar gap between the last observation and target_end_date.
- If history is empty (n == 0), output 0.0.
- Clip to nonnegative and ensure finiteness.

Rationale:
- Pure persistence (n000) achieved MAE 525.77, the best score in the
  ancestor path. All subsequent additions (two-week averaging, seasonal
  analogue blending) degraded performance. The April persistence level
  (~151) is closer to actual October/November target values than the
  previous year's seasonal level, so the seasonal blend adds more
  absolute error than it removes.
- This is the simplest possible method with no failure modes beyond
  the input file being malformed.

Deviation from parent (n043): The parent used a two-week average for
short-gap origins and a seasonal-analogue blend for long-gap origins.
This implementation reverts to pure persistence across all origins,
as directed by the planner hypothesis.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    history_path = "./input/history.csv"
    task_path = "./input/task.json"
    output_path = "./working/prediction.json"

    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open(task_path, "r") as f:
        task = json.load(f)

    os.makedirs("./working", exist_ok=True)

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