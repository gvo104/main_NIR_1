```python
"""
Naive Latest Observation forecaster for weekly California influenza hospital admissions.

Mechanism: The most recent observed admission count (by calendar date) is used
directly as the one-week-ahead point forecast. This is the simplest regime-agnostic
baseline: when the target is in the same seasonal phase as the last observation
(short lag), it captures current intensity well. For long lags where the season
changes dramatically, accuracy degrades, but the forecast remains valid and
deterministic.

Applicability: Any non-empty history with at least one dated observation.
Fallback: If history is empty or unreadable, output 0.

No learned parameters, no calendar alignment beyond selecting the latest date.
"""

import json
import os
import sys
import pandas as pd


def main():
    # Ensure output directory exists
    os.makedirs("./working", exist_ok=True)

    # Read task.json for context (not strictly needed for this model, but part of contract)
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    # Read history
    try:
        df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    except Exception:
        # Fallback: empty or unreadable history
        prediction = 0
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    if df.empty:
        prediction = 0
    else:
        # Identify the row with the maximum date (last observation)
        last_row = df.loc[df["date"].idxmax()]
        prediction = float(last_row["admissions"])

    # Ensure prediction is finite and nonnegative
    if not (prediction >= 0) or prediction != prediction:  # NaN check
        prediction = 0.0

    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```