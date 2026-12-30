

```python
#!/usr/bin/env python3
"""
Naive Last Observed Value forecast for weekly Florida influenza hospital admissions.

Mechanism: The forecast is the admissions value from the last row of history.csv,
clipped to be nonnegative. This is a short-term persistence model that works best
when the last observation is close to the target date (short lag regime).

Applicability: Most effective when target_lag_days is small (≤14 days). For long
lags (161-203 days), the last observation may be months stale and will under-predict
seasonal peaks, but it remains a valid point forecast.

No calendar alignment or training is required.
"""

import json
import os
import math
import pandas as pd


def main():
    # Read input
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    # Read task.json (for context; not strictly needed for this model)
    with open(task_path, "r") as f:
        task = json.load(f)

    # Read history
    if os.path.exists(history_path):
        df = pd.read_csv(history_path)
    else:
        df = pd.DataFrame(columns=["date", "admissions"])

    # Fallback: if history is empty or missing admissions column, output 0
    if df.empty or "admissions" not in df.columns:
        prediction = 0.0
    else:
        # Get the last row's admissions value
        last_value = df["admissions"].iloc[-1]
        prediction = float(last_value)
        # Clip to nonnegative
        prediction = max(0.0, prediction)

    # Ensure it's finite
    if not math.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```