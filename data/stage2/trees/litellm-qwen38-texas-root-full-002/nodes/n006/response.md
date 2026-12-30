

```python
"""
Seasonal naive forecast (prior-year same-week) for weekly Texas influenza hospital admissions.

Mechanism: Compute the prior-year target date (target_end_date - 365 days).
Find the observation in history whose date is closest to this prior-year target.
If the closest observation is within 14 days, use its value as the forecast.
Otherwise, fall back to the median of the last min(12, n) observations.

Applicability: Works for all forecast origins (both short-lag and long-lag).
The seasonal naive approach leverages the recurring annual pattern in influenza
hospitalizations, which is more reliable than trend extrapolation for this domain.

Deviation from parent: Replaces the 6-week linear trend extrapolation with a
direct seasonal anchor. The parent's trend extrapolation (MAE 538.4) was worse
than the persistence baseline (MAE 514.3), indicating that extrapolating a
noisy short trend adds error rather than reducing it. The prior-year same-week
value captures the seasonal level directly without introducing trend noise.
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

        # Find the observation closest to prior_year_target
        date_diffs = (df["date"] - prior_year_target).abs()
        min_diff_idx = date_diffs.idxmin()
        min_diff_days = int(date_diffs.loc[min_diff_idx].days)

        if min_diff_days <= 14:
            # Main mechanism: use the prior-year same-week value
            prediction = float(df["admissions"].loc[min_diff_idx])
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