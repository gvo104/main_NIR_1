

```python
"""
Long-lag multi-week seasonal average for weekly Florida influenza hospital
admissions forecasting.

Mechanism:
- If the gap between the last observation date and target_end_date is <= 60 days,
  use the last observed admissions value (persistence).
- If gap > 60 days, compute the seasonal target as target_end_date - 364 days.
  Select all history rows whose dates fall within [seasonal_target - 14 days,
  seasonal_target + 14 days] (inclusive). If at least 1 such row exists,
  seasonal_component = mean of their admissions. If 0 exist, use the median
  of all admissions as fallback. Then:
  prediction = 0.5 * last_value + 0.5 * seasonal_component.
- Fallback: if history has < 2 rows, use the single value.
- Clamp prediction to >= 0.

Rationale: A single analogue week is noisy; averaging all observations within
±14 days of the seasonal target reduces variance in the long-lag seasonal
component, yielding a more stable estimate of the seasonal level and lower MAE
on the 7 long-lag origins compared to the parent's single-point analogue.

No material deviation from the planner direction.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback: if history has fewer than 2 rows, use the single value
    if len(df) < 2:
        prediction = max(0.0, float(df.iloc[0]["admissions"]))
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Get last observation
    last_date = df.iloc[-1]["date"]
    last_value = float(df.iloc[-1]["admissions"])

    # Compute gap in calendar days
    gap = (target_end_date - last_date).days

    if gap <= 60:
        # Short lag: use the most recent observed value
        prediction = last_value
    else:
        # Long lag: blend last value with multi-week seasonal average at 50/50
        seasonal_target = target_end_date - pd.Timedelta(days=364)
        window_start = seasonal_target - pd.Timedelta(days=14)
        window_end = seasonal_target + pd.Timedelta(days=14)

        # Select all rows within the inclusive window
        mask = (df["date"] >= window_start) & (df["date"] <= window_end)
        seasonal_rows = df.loc[mask, "admissions"]

        if len(seasonal_rows) >= 1:
            seasonal_component = float(seasonal_rows.mean())
        else:
            # Fallback: median of all observations
            seasonal_component = float(np.median(df["admissions"].values))

        prediction = 0.5 * last_value + 0.5 * seasonal_component

    # Ensure finite and nonnegative
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```