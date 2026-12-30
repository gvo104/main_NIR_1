

```python
"""
Analogue-dominant long-lag blend (30/70) for weekly Florida influenza hospital admissions.

Mechanism:
- Compute gap = (target_end_date - last_observation_date).days
- If gap <= 60 (short lag): prediction = last_value (pure persistence)
- If gap > 60 (long lag):
  - Find annual analogue: the observation whose date is closest to (target_end_date - 364 days)
  - If no observation within 14 days of the analogue date, use median of all admissions
  - prediction = 0.3 * last_value + 0.7 * analogue_value
- Clamp to >= 0.

Rationale: For long-lag origins (gap > 60 days), the last observation is from a
different flu season (e.g., spring) while the target is in fall. The annual analogue
(same week last year) is more relevant than the current spring level. Weighting the
analogue at 70% and the last value at 30% reduces contamination from the irrelevant
spring level while retaining some information from the current year's observed magnitude.

Deviation from parent: The parent used two-week smoothed persistence for short-lag
and a 50/50 blend for long-lag. This direction uses pure persistence for short-lag
and a 30/70 blend (favouring the analogue) for long-lag.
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
        # Long lag: blend last value with annual analogue (30/70)
        analogue_target = target_end_date - pd.Timedelta(days=364)

        # Find the row whose date is closest to the analogue target
        date_diffs = (df["date"] - analogue_target).abs()
        idx = date_diffs.idxmin()
        min_diff_days = date_diffs[idx].days

        if min_diff_days <= 14:
            analogue_value = float(df.iloc[idx]["admissions"])
        else:
            # Fallback for analogue: median of all observations
            analogue_value = float(np.median(df["admissions"].values))

        prediction = 0.3 * last_value + 0.7 * analogue_value

    # Ensure finite and nonnegative
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```