

```python
"""
Momentum-adjusted persistence for short-lag NY influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv.
2. Compute gap_days = (target_end_date - last_observation_date).days.
3. If gap_days <= 21 (short-lag branch):
   a. Let v1, v2, v3 be the last 3 admissions values (oldest to newest).
   b. If v1 < v2 < v3 (strictly increasing): forecast = v3 + 0.25*(v3 - v2)
   c. If v1 > v2 > v3 (strictly decreasing): forecast = v3 - 0.25*(v2 - v3)
   d. Otherwise (non-monotonic): forecast = v3 (persistence)
   e. If fewer than 3 rows: use the last available value (persistence).
4. If gap_days > 21 (long-lag branch, unchanged from parent):
   a. Compute analogue_date = target_end_date - 364 days.
   b. Find all rows where |date - analogue_date| <= 21 days.
   c. If at least one is found: forecast = mean of their admissions values.
   d. If none within ±21 days: fall back to closest observation within ±28 days;
      if none within ±28 days, use median of all admissions.
5. Clip to nonnegative.

Deviation from parent: The short-lag branch now uses momentum-adjusted
persistence instead of pure persistence. When the last 3 observations are
strictly monotonic, a small momentum term (0.25× the last step) captures
the trend direction, reducing under-prediction during rising phases of
influenza seasons that dominate the short-lag origins.

No learned parameters; fully deterministic; runs in <1 second.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json") as f:
        task = json.load(f)

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # If history is empty, forecast = 0
    if len(history) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Compute gap in days between last observation and target end date
    last_date = history["date"].iloc[-1]
    gap_days = (target_end_date - last_date).days

    if gap_days <= 21:
        # Short-lag branch: momentum-adjusted persistence
        n = len(history)
        if n >= 3:
            v1 = float(history["admissions"].iloc[-3])
            v2 = float(history["admissions"].iloc[-2])
            v3 = float(history["admissions"].iloc[-1])

            if v1 < v2 < v3:
                # Strictly increasing: add momentum
                forecast = v3 + 0.25 * (v3 - v2)
            elif v1 > v2 > v3:
                # Strictly decreasing: subtract momentum
                forecast = v3 - 0.25 * (v2 - v3)
            else:
                # Non-monotonic: persistence
                forecast = v3
        else:
            # Fewer than 3 rows: use last available value
            forecast = float(history["admissions"].iloc[-1])
    else:
        # Long-lag branch: seasonal analogue (unchanged from parent)
        analogue_date = target_end_date - pd.Timedelta(days=364)
        date_diffs = (history["date"] - analogue_date).abs()

        # Primary: mean of all observations within ±21 days
        mask_21 = date_diffs <= pd.Timedelta(days=21)
        if mask_21.any():
            forecast = float(history.loc[mask_21, "admissions"].mean())
        else:
            # Fallback: closest within ±28 days
            mask_28 = date_diffs <= pd.Timedelta(days=28)
            if mask_28.any():
                idx_A = date_diffs.idxmin()
                forecast = float(history["admissions"].iloc[idx_A])
            else:
                # No close analogue available; fall back to median
                forecast = float(history["admissions"].median())

    # Clip to nonnegative
    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```