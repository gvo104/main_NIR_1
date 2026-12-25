

```python
"""
Seasonal naive forecast: annual analogue at same calendar week.

Mechanism: The value from the same calendar period in the prior year
(target_end_date - 364 days, i.e., exactly 52 weeks) is used as the
point forecast. This leverages the strong ~52-week seasonality in
influenza hospital admissions.

Applicability: Works regardless of observation lag because prior-year
data is always present in the history (history spans at least 2 full
flu seasons).

Fallback: If no observation is within 7 days of the analogue date,
use the median of all available observations.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])

    # Compute analogue date (exactly 52 weeks prior)
    analogue_date = target_end_date - pd.Timedelta(days=364)

    # Find the row closest to analogue_date within 7 days
    history["diff"] = (history["date"] - analogue_date).abs()
    mask = history["diff"] <= pd.Timedelta(days=7)

    if mask.any():
        closest_idx = history["diff"][mask].idxmin()
        prediction = history.loc[closest_idx, "admissions"]
    else:
        # Fallback: median of all observations
        prediction = history["admissions"].median()

    # Clamp to nonnegative and ensure finite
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