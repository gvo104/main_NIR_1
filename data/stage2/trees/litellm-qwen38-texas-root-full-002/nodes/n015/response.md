

```python
"""
Neighborhood seasonal reference forecast for weekly Texas influenza hospital admissions.

Mechanism: Compute the prior-year target date (target_end_date - 365 days).
Find all observations whose date falls within ±14 days of this prior-year target.
The forecast is the median of those observations' admissions values.
This is more robust to single-week anomalies (spikes or reporting gaps) than
using a single closest point, as it smooths over outlier weeks in the
prior-year seasonal reference.

Fallback: If no observations fall within ±14 days of the prior-year target,
use the median of the last min(12, n) observations.

Applicability: Works for all forecast origins (both short-lag and long-lag).
The seasonal naive approach leverages the recurring annual pattern in influenza
hospitalizations, which is more reliable than trend extrapolation for this domain.

Deviation from parent: Replaces the single closest-observation selection with
a neighborhood median over all observations within ±14 days of the prior-year
target date. This reduces variance in the seasonal reference without changing
the core mechanism.
"""

import json
import math
import os

import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read and prepare history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter to observations available by target_end_date
    df = df[df["date"] <= target_end_date].reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        # Compute prior-year target date
        prior_year_target = target_end_date - pd.Timedelta(days=365)

        # Find all observations within ±14 days of prior_year_target
        date_diffs = (df["date"] - prior_year_target).abs()
        mask = date_diffs <= pd.Timedelta(days=14)
        W = df[mask]

        if len(W) >= 1:
            # Main mechanism: median of all observations in the neighborhood
            prediction = float(W["admissions"].median())
        else:
            # Fallback: median of last min(12, n) observations
            k = min(12, n)
            prediction = float(df["admissions"].iloc[-k:].median())

    # Final safety: ensure finite and nonnegative
    if not math.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```