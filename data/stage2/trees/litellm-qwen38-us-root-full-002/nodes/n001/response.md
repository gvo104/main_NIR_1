

```python
"""
Naive last-observation model for weekly US influenza hospital admissions.

Mechanism: The forecast is simply the most recent observed admissions value
from history.csv. During seasonal onset (short-lag origins, ~14 days from last
observation to target), the series is rising so this provides a valid lower-bound
anchor. For long-lag origins (last observation is end-of-season, up to 203 days
before target), it underperforms but still produces a valid finite nonnegative
number.

Applicability: All 35 rolling forecast origins. Minimum data: 1 row.
Fallback: if history.csv is empty, prediction is 0.
"""

import json
import os

import pandas as pd


def main():
    history_path = "./input/history.csv"

    df = pd.read_csv(history_path)

    if df.empty:
        prediction = 0.0
    else:
        prediction = float(df.iloc[-1]["admissions"])

    # Ensure nonnegative (admissions are nonnegative integers, but guard just in case)
    prediction = max(0.0, prediction)

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```