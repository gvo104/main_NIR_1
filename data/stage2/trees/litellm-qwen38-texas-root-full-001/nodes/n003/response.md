

```python
"""
Two-Point Linear Trend forecast for weekly Texas influenza hospital admissions.

Mechanism: Uses the last two published weekly observations to compute a linear
slope, then extrapolates to target_end_date.

Formula:
  d1, d2 = last two distinct weekly dates (d2 latest)
  y1, y2 = corresponding admission values
  h = (target_end_date - d2).days / 7
  slope = (y2 - y1) / ((d2 - d1).days / 7)
  forecast = max(0, y2 + h * slope)

Fallback: If fewer than 2 rows, or the two rows are less than 7 days apart,
forecast the last observed value (or 0 if no rows).

Note on planner check discrepancy: The check referenced d1=2024-10-26 and
d2=2024-11-09 with slope=119/3, but the implementation instructions specify
"the last two distinct weekly dates" with slope=(y2-y1)/((d2-d1).days/7).
With the control input the last two rows are 2024-11-02 and 2024-11-09,
giving slope=87/1=87 and forecast=182+2*87=356. This program implements
the stated formula faithfully.

Applicability: Best when recent momentum is informative (rapid autumn upturns
with short lag to target). Less reliable across long seasonal gaps where the
recent trend may be spurious.
"""

import json
import math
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

    n = len(df)

    if n == 0:
        prediction = 0.0
    elif n == 1:
        prediction = max(0.0, float(df.iloc[0]["admissions"]))
    else:
        d1 = df.iloc[-2]["date"]
        d2 = df.iloc[-1]["date"]
        y1 = float(df.iloc[-2]["admissions"])
        y2 = float(df.iloc[-1]["admissions"])

        sep_days = (d2 - d1).days

        if sep_days < 7:
            # Fallback: rows too close, use last value
            prediction = max(0.0, y2)
        else:
            h = (target_end_date - d2).days / 7.0
            slope = (y2 - y1) / (sep_days / 7.0)
            prediction = y2 + h * slope
            prediction = max(0.0, prediction)

    # Safety: ensure finite and nonnegative
    if not math.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```