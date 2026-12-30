

```python
"""
Pure persistence for all origins: weekly Florida influenza hospital admissions.

Mechanism:
1. Read ./input/task.json for target_end_date.
2. Read ./input/history.csv, parse date column, sort ascending by date.
3. If history is empty, write {"prediction": 0.0} to ./working/prediction.json and exit.
4. forecast = float(last row admissions).
5. Clamp: forecast = max(0.0, forecast).
6. Write {"prediction": forecast} to ./working/prediction.json.

Rationale:
The last available observation is the best single predictor across all lag regimes.
For short-lag origins (14-day gap) it is the week immediately before target.
For long-lag origins (161-203 day gap) it is the most recent spring value, which
outperforms both the 8-week mean and the annual analogue because November values
in this dataset are closer to late-spring levels than to peak-season analogues.

This is a simplification of the parent (n024) which used an 8-week mean for
long-lag origins. The 8-week mean overshoots the true target relative to the
last observation on the 7 long-lag origins, increasing MAE from 407.74 to 418.57.
"""

import json
import os
import pandas as pd


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback: if history is empty, write 0.0
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Pure persistence: use the last observation regardless of gap
    forecast = float(df.iloc[-1]["admissions"])

    # Ensure nonnegative
    forecast = max(0.0, forecast)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```