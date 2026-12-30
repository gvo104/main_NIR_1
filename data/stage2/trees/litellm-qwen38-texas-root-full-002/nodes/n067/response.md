

```python
"""
Wider robust seasonal window (median, ±21 days) for weekly Texas influenza hospital admissions.

Mechanism: Compute the prior-year target date (target_end_date - 365 days).
Find all observations whose date falls within ±21 days of this prior-year target.
The forecast is the median of their admissions values.

Rationale: The median is proven superior to exponential weighting (n015 MAE 429.36
vs n032 MAE 456.68). Widening the window from ±14 to ±21 days provides more data
points for the median, reducing variance from sparse observations and improving
robustness against reporting gaps and single-week anomalies.

Fallback: If no observations fall within ±21 days of the prior-year target,
use the median of the last min(12, n) observations.

Applicability: Works for all forecast origins (both short-lag and long-lag).
The seasonal naive approach leverages the recurring annual pattern in influenza
hospitalizations, which is more reliable than trend extrapolation for this domain.

Deviation from parent: Replaces exponential distance-weighted average with a simple
median, and widens the window from ±14 to ±21 days for additional robustness.
"""

import json
import math
import os

import numpy as np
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

        # Find all observations within ±21 days of prior_year_target
        date_diffs = (df["date"] - prior_year_target).abs()
        mask = date_diffs <= pd.Timedelta(days=21)
        W = df[mask].copy()

        if len(W) >= 1:
            # Main mechanism: median of admissions in the ±21-day window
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