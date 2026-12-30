

```python
"""
Pure persistence for short-lag origins, raw 52-week analogue for long-lag origins.

Mechanism:
  1. Load history.csv and task.json. Parse dates, sort by date.
  2. Compute gap_days = (target_end_date - last_observation_date).days.
  3. If gap_days <= 21: prediction = last observation (pure persistence).
  4. If gap_days > 21:
     a. analogue_date = target_end_date - 364 days.
     b. Find the observation in the series closest to analogue_date.
     c. If within ±7 days: prediction = that observation's value (raw analogue).
     d. Otherwise: prediction = last observation (persistence fallback).
  5. Clip to max(0, prediction); if non-finite, set to 0.

Rationale:
  The persistence baseline (MAE 275.23) outperformed the parent blend (MAE 298.02).
  The parent's 15% seasonal weight on short-lag origins adds noise, and its multiplicative
  ratio on long-lag origins inflates forecasts by comparing spring peak levels to November
  levels. This implementation removes both sources of error: pure persistence for the 28
  short-lag origins, and the raw 52-week analogue (no ratio adjustment) for the 7 long-lag
  origins.

Fallbacks:
  - Empty series → 0.
  - No analogue within ±7 days → persistence.
  - Non-finite → 0.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Load task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.to_datetime(task["target_end_date"])

    # Load and prepare history
    df = pd.read_csv("./input/history.csv")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    series = df.set_index("date")["admissions"].astype(float)

    if len(series) == 0:
        prediction = 0.0
    else:
        # Compute gap between last observation and target
        gap_days = (target_end_date - series.index[-1]).days

        if gap_days <= 21:
            # Short-lag: pure persistence
            prediction = float(series.iloc[-1])
        else:
            # Long-lag: raw 52-week analogue
            analogue_date = target_end_date - pd.Timedelta(days=364)
            idx = series.index.get_indexer([analogue_date], method="nearest")[0]
            if idx >= 0 and abs((series.index[idx] - analogue_date).days) <= 7:
                prediction = float(series.iloc[idx])
            else:
                # Fallback to persistence if no close analogue
                prediction = float(series.iloc[-1])

    # Ensure nonnegative and finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```