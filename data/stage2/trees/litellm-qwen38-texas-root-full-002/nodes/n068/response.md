

```python
"""
EWMA momentum blend for one-week-ahead forecasting of weekly Texas influenza hospital admissions.

Mechanism:
1. Read history.csv and task.json.
2. Compute the seasonal reference: median of observations within ±14 days of (target_end_date - 365).
   Fallback: median of last min(12, n) observations if no observations fall within the window.
3. Determine short-lag: (target_end_date - last_obs_date).days <= 28.
4. If short-lag: compute EWMA with alpha=0.5 over the last min(6, n) observations in chronological order.
   Initialize with the first of these observations, then ewma_t = 0.5 * x_t + 0.5 * ewma_{t-1}.
   Forecast = 0.7 * seasonal_reference + 0.3 * ewma_value.
5. If long-lag (gap > 28 days): forecast = seasonal_reference.
6. Fallback: if n=0, prediction=0. If n=1, EWMA equals that single value.
7. Clamp to finite nonnegative. Write to ./working/prediction.json.

Rationale: The EWMA with alpha=0.5 (half-life ~1 week) over the last 6 observations
captures the current epidemic trajectory (acceleration or decay) better than a fixed
median of 3 weeks. On short-lag origins where the epidemic is in a rapid growth or
decay phase, this momentum-consistent forecast should lower MAE compared to the
parent's median-of-3 recent level.

Deviation from parent: Replaces the median of last 3 observations with an EWMA
(alpha=0.5) over the last min(6, n) observations for the recent-level component
in the short-lag blend.
"""

import json
import math
import os

import pandas as pd


def compute_ewma(values, alpha=0.5):
    """Compute EWMA over a list of values, initialized with the first value."""
    if len(values) == 0:
        return 0.0
    ewma = values[0]
    for x in values[1:]:
        ewma = alpha * x + (1.0 - alpha) * ewma
    return ewma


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
            # Short-lag: blend with EWMA recent level
            k_recent = min(6, n)
            recent_values = df["admissions"].iloc[-k_recent:].tolist()
            ewma_value = compute_ewma(recent_values, alpha=0.5)
            prediction = 0.7 * seasonal_reference + 0.3 * ewma_value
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