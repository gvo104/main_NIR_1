

```python
"""
Naive Last Observation forecast for weekly Illinois influenza hospital admissions.

Mechanism: The forecast is the admissions value of the last row in history.csv,
clamped to be nonnegative. This serves as a simple baseline that captures the
current level when the last observation is recent (short-lag regime). In the
long-lag regime (last observation > 60 days before target), this provides an
unreliable estimate from the wrong season.

Applicability: Most reliable when the last observation is 1-2 weeks old and
in-season. Unreliable when there is a large seasonal gap between the last
observation and the target date.

No fitting or calendar computation needed.
"""

import json
import os
import pandas as pd


def main():
    # Read task.json
    task_path = "./input/task.json"
    with open(task_path, "r") as f:
        task = json.load(f)

    # Read history
    history_path = "./input/history.csv"
    df = pd.read_csv(history_path, parse_dates=["date"])

    # Handle edge case: empty history
    if len(df) == 0:
        prediction = 0.0
    else:
        # Get the last row's admissions value
        last_value = df.iloc[-1]["admissions"]
        prediction = max(0, float(last_value))

    # Ensure prediction is finite and nonnegative
    if not (prediction == prediction):  # NaN check
        prediction = 0.0
    if prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```