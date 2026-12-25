

```python
"""
Single-year seasonal reference for long-lag forecasting of NY influenza hospital admissions.

Mechanism:
- For short-lag origins (lag_days <= 28): forecast = last row's admissions (persistence).
- For long-lag origins (lag_days > 28): compute ref = target_end_date - 364 days.
  Find the row in history whose date is closest to ref within ±14 days.
  If found, forecast = that row's admissions value.
  If not found, fall back to the overall median of all admissions in history.

Applicability: For long-lag origins where the most recent observation is far from
the target date, the same-calendar-week value from the most recent year is the
best available proxy for the current season's seasonal pattern. Averaging across
multiple years dilutes the signal because epidemic intensity shifts year to year
and older seasons carry different structural characteristics that bias the mean.

Deviation from parent: The parent averages across multiple years (k=1,2,3,...).
This simplifies to a single k=1 lookup, which avoids dilution with less-relevant
older seasons that may have different structural characteristics.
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

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Compute lag in days
    lag_days = (target_end_date - df["date"].max()).days

    if lag_days <= 28:
        # Short lag: persistence (last row's admissions)
        forecast = float(df["admissions"].iloc[-1])
    else:
        # Long lag: single-year seasonal reference (k=1)
        ref = target_end_date - pd.Timedelta(days=364)

        # Find closest date within ±14 days
        date_diffs = (df["date"] - ref).abs()
        mask = date_diffs <= pd.Timedelta(days=14)

        if mask.any():
            idx = date_diffs[mask].idxmin()
            forecast = float(df.loc[idx, "admissions"])
        else:
            # Fallback: overall median
            forecast = float(df["admissions"].median())

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```