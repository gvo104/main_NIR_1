

```python
"""
Seasonal reference blended with recent level for short-lag origins.

Mechanism:
1. Compute the prior-year target date (target_end_date - 365 days).
2. Find all observations whose date falls within ±14 days of this prior-year target.
   The seasonal reference is the median of those observations' admissions values.
   Fallback: if no observations fall within ±14 days, use the median of the last min(12, n) observations.
3. Determine if this is a short-lag origin: check if (target_end_date - last_observation_date).days <= 28.
4. If short-lag: compute recent_median = median of the last 3 observations (or all available if fewer than 3).
   Compute blend = 0.7 * seasonal_reference + 0.3 * recent_median.
5. If long-lag (gap > 28 days): use seasonal_reference alone.
6. Ensure output is finite and nonnegative.

Rationale: For origins where the last observation is within 28 days of the target,
the recent observations reflect the current epidemic level, which may differ from
the prior-year level due to inter-annual variation in epidemic intensity. A weighted
blend hedges between the two signals, expected to lower MAE on short-lag origins
where the current level deviates from the prior-year reference.

Deviation from parent: Adds a blending step for short-lag origins that incorporates
the recent epidemic level (median of last 3 observations) with a 0.3 weight,
reducing over-reliance on the prior-year seasonal reference when current conditions
differ.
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
        # Step 1-2: Compute seasonal reference
        prior_year_target = target_end_date - pd.Timedelta(days=365)
        date_diffs = (df["date"] - prior_year_target).abs()
        mask = date_diffs <= pd.Timedelta(days=14)
        W = df[mask]

        if len(W) >= 1:
            seasonal_reference = float(W["admissions"].median())
        else:
            # Fallback: median of last min(12, n) observations
            k = min(12, n)
            seasonal_reference = float(df["admissions"].iloc[-k:].median())

        # Step 3: Determine if short-lag
        last_obs_date = df["date"].iloc[-1]
        gap_days = (target_end_date - last_obs_date).days

        # Step 4-5: Blend or use seasonal reference alone
        if gap_days <= 28:
            # Short-lag: blend with recent level
            k_recent = min(3, n)
            recent_median = float(df["admissions"].iloc[-k_recent:].median())
            prediction = 0.7 * seasonal_reference + 0.3 * recent_median
        else:
            # Long-lag: use seasonal reference alone
            prediction = seasonal_reference

    # Step 6: Final safety: ensure finite and nonnegative
    if not math.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```