

```python
"""
Multi-year Seasonal Mean: same calendar week across all available years.

Mechanism:
  For k = 1, 2, 3, ...:
    anchor_k = target_end_date - 364*k days (preserves Saturday alignment)
    Find the observation in history closest to anchor_k within ±4 days.
    Collect the admission value if found.
  Stop when anchor_k falls before the first date in history.
  Forecast = mean of all collected values.

Fallbacks:
  - 1 match: use that single value (reduces to annual analogue).
  - 0 matches: use overall median of history.

Applicability:
  Provides a robust seasonal baseline by averaging the same calendar week
  across years, smoothing year-to-year magnitude variation. Most useful when
  the current season's trajectory is uncertain (long lag) or when a single
  analogue may be atypical.
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        forecast = 0.0
    else:
        first_date = df["date"].iloc[0]

        # Multi-year seasonal mean: collect same-week values from prior years
        matches = []
        k = 1
        while True:
            anchor = target_end_date - timedelta(days=364 * k)
            anchor_ts = pd.Timestamp(anchor)

            # Stop when anchor is before the first available observation
            if anchor_ts < first_date:
                break

            # Find the observation closest to the anchor
            diffs = (df["date"] - anchor_ts).abs()
            closest_idx = diffs.idxmin()
            diff_days = diffs.iloc[closest_idx].days

            if diff_days <= 4:
                matches.append(float(df["admissions"].iloc[closest_idx]))

            k += 1

        # Determine forecast based on number of matches
        if len(matches) >= 2:
            forecast = float(np.mean(matches))
        elif len(matches) == 1:
            forecast = float(matches[0])
        else:
            forecast = float(df["admissions"].median())

    # Ensure finite and nonnegative
    forecast = max(0.0, forecast)
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write prediction
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```