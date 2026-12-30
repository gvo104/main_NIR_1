

```python
"""
Multi-week seasonal analogue with 50/50 blend for long-lag origins.

Mechanism:
- Compute gap = (target_end_date - last_observation_date).days
- If gap <= 60 (short lag): prediction = last_value (pure persistence)
- If gap > 60 (long lag):
  - Compute analogue_target = target_end_date - 364 days
  - Select ALL rows where |date - analogue_target| <= 14 days
  - If at least one row found: analogue_value = mean of their admissions
  - If none found: analogue_value = median of all admissions (fallback)
  - prediction = 0.5 * last_value + 0.5 * analogue_value
- Clamp to >= 0.

Rationale: For long-lag origins, the last observation is from a different flu season
while the target is in fall. The annual analogue (same week last year) is more relevant.
Using a ±14 day window around the analogue date captures 2-3 weeks of data, reducing
variance from single-week anomalies. The 50/50 weight (validated in n006 at 405.94 vs
n033 at 410.15) better balances the irrelevant spring last-value with the fall seasonal
signal.

Deviation from parent (n033): The parent used a single closest observation for the
analogue with a 30/70 blend. This direction uses a multi-week window (±14 days) for
the analogue with a 50/50 blend, based on evidence that averaging multiple weeks
reduces variance and the 50/50 weight performed better in validation.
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

    # Fallback: if no history rows, output 0.0
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Get last observation
    last_date = df.iloc[-1]["date"]
    last_value = float(df.iloc[-1]["admissions"])

    # Compute gap in calendar days
    gap = (target_end_date - last_date).days

    if gap <= 60:
        # Short lag: pure persistence
        prediction = last_value
    else:
        # Long lag: blend last value with multi-week annual analogue (50/50)
        analogue_target = target_end_date - pd.Timedelta(days=364)

        # Find all rows within ±14 days of the analogue target
        date_diffs = (df["date"] - analogue_target).abs()
        mask = date_diffs <= pd.Timedelta(days=14)
        matched_rows = df[mask]

        if len(matched_rows) >= 1:
            analogue_value = float(matched_rows["admissions"].mean())
        else:
            # Fallback: median of all observations
            analogue_value = float(np.median(df["admissions"].values))

        prediction = 0.5 * last_value + 0.5 * analogue_value

    # Ensure finite and nonnegative
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```