```python
#!/usr/bin/env python3
"""
Annual Analogue (52-week offset) forecasting for weekly US influenza hospital admissions.

Mechanism: The admissions value at the same calendar position last year
(target_end_date - 364 days) is used as the point forecast. This leverages
the strong annual seasonality in flu hospital admissions.

Applicability: Most reliable in the long_lag regime where no recent momentum
data exists. Serves as a sanity anchor in the short_lag regime.

Fallback: If history has fewer than 55 rows, use the median of all observations
as a flat seasonal estimate. Otherwise, always select the observation whose date
is closest to target_minus_52 (covers the ±14-day and beyond cases uniformly).
"""

import json
import os

import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    if n_rows < 55:
        # Fallback: insufficient history for a same-period-last-year match
        prediction = float(df["admissions"].median())
    else:
        # Main mechanism: annual analogue at 364-day (52-week) offset
        target_minus_52 = target_end_date - pd.Timedelta(days=364)

        # Find the row whose date is closest to target_minus_52
        date_diffs = (df["date"] - target_minus_52).abs()
        idx = date_diffs.idxmin()
        prediction = float(df.loc[idx, "admissions"])

    # Ensure finite and nonnegative
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```