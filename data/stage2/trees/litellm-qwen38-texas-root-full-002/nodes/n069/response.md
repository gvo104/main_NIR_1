

```python
"""
Multi-year seasonal reference blended with recent level for short-lag origins.

Mechanism:
1. For each year offset k = 1, 2, 3, compute the reference date = target_end_date - 365*k days.
   Find all observations whose date falls within ±14 days of this reference date.
2. Collect all such observations across all k values. The seasonal reference is the
   median of all collected admissions values.
3. Fallback: if no observations are found for any k, use the median of the last
   min(12, n) observations.
4. Determine short-lag: (target_end_date - last_obs_date).days <= 28.
5. If short-lag: forecast = 0.7 * seasonal_reference + 0.3 * median of last min(3, n) observations.
6. If long-lag: forecast = seasonal_reference.
7. Clamp to finite nonnegative.

Rationale: A single prior-year observation is a noisy estimate of the typical seasonal
level at the target date. Pooling observations from all available prior years within
±14 days of the corresponding date reduces variance in the seasonal reference,
particularly beneficial for long-lag origins where the seasonal reference is the
sole signal.

Deviation from parent: The parent uses only k=1 (single prior year). This implementation
extends to k=1,2,3 to pool multi-year seasonal evidence, reducing variance in the
seasonal reference estimate.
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
        # Step 1-2: Compute multi-year seasonal reference
        collected_values = []

        for k in range(1, 4):
            ref_date = target_end_date - pd.Timedelta(days=365 * k)
            date_diffs = (df["date"] - ref_date).abs()
            mask = date_diffs <= pd.Timedelta(days=14)
            matched = df[mask]
            if len(matched) > 0:
                collected_values.extend(matched["admissions"].tolist())

        if len(collected_values) >= 1:
            seasonal_reference = float(pd.Series(collected_values).median())
        else:
            # Fallback: median of last min(12, n) observations
            k_fb = min(12, n)
            seasonal_reference = float(df["admissions"].iloc[-k_fb:].median())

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