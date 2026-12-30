

```python
"""
Pure persistence for short-lag origins, with annual analogue blend for long-lag
origins, for weekly Florida influenza hospital admissions.

Mechanism:
- Compute gap = (target_end_date - last_observation_date).days
- If gap <= 60 (short lag):
  - prediction = last_value (the single most recent observation)
- If gap > 60 (long lag):
  - Blend 50/50: prediction = 0.5 * last_value + 0.5 * analogue_value
  - Analogue is the observation closest to (target_end_date - 364 days)
  - If no observation within 14 days of analogue date, use median of all observations
- Clamp to >= 0.

Rationale: The parent (n015) used a two-week mean for short-lag origins, which
diluted the most recent signal with a lagging value, increasing MAE from ~406
to 485. Reverting to pure persistence for gap <= 60 days recovers n006-level
performance because the most recent week is the strongest predictor of next
week in a rapidly evolving flu season.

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

    # Fallback: if history is empty, output 0
    if len(df) < 1:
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
        # Short lag: pure persistence (single most recent observation)
        prediction = last_value
    else:
        # Long lag: blend last value with annual analogue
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