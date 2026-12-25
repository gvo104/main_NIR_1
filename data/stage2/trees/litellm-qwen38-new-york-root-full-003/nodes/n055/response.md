

```python
"""
Exponentially-weighted multi-year seasonal average for long-lag origins with
seasonal analogue ratio for short-lag origins.

Mechanism:
- Read task.json and history.csv.
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 28 (short-lag):
  (1) Compute swly_date = target_end_date - 364 days.
  (2) Find the row in history closest to swly_date within ±7 days; call its value swly_val.
  (3) Find the row in history closest to swly_date + 7 days within ±7 days; call its value next_val.
  (4) If swly_val > 0 and next_val is found: forecast = (last_observed / swly_val) * next_val.
  (5) Fallback: if swly_val is 0 or not found, or next_val not found, use persistence (last_observed).
- If lag_days > 28 (long-lag):
  (1) For k = 1 to 10, find the row closest to target_end_date - 364*k within ±14 days;
      collect (k, value) pairs. Stop when target_end_date - 364*k is before min_date - 14 days.
  (2) If no values found, forecast = median of all admissions.
  (3) Otherwise, compute weights w_k = exp(-0.3 * k) for each found value.
  (4) forecast = sum(w_k * val_k) / sum(w_k).
  (5) Clip to [0, inf], ensure finite.

Applicability: Recent influenza seasons are more predictive of the upcoming season
than older ones due to evolving viral strains and waning population immunity.
Exponentially weighting the multi-year seasonal average with half-life ~2.3 years
(decay rate 0.3 per year) makes the long-lag forecast more responsive to the most
recent seasonal regime, reducing MAE on the 7 long-lag origins.

Deviation from parent: The parent used an unweighted mean for the long-lag branch.
This replaces it with an exponentially weighted average where w_k = exp(-0.3*k),
giving more weight to the most recent same-week observation (k=1) and less to
older years. The short-lag branch is unchanged from the parent.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_value(df, target_date, max_days=7):
    """Find the admissions value from the row closest to target_date within max_days.
    Returns None if no row is within the tolerance."""
    date_diffs = (df["date"] - target_date).abs()
    mask = date_diffs <= pd.Timedelta(days=max_days)
    if not mask.any():
        return None
    idx = date_diffs[mask].idxmin()
    return float(df.loc[idx, "admissions"])


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    last_observed_date = df["date"].max()
    last_observed = float(df["admissions"].iloc[-1])

    # Compute lag in days
    lag_days = (target_end_date - last_observed_date).days

    if lag_days <= 28:
        # Short lag: seasonal analogue ratio
        swly_date = target_end_date - pd.Timedelta(days=364)
        next_week_date = swly_date + pd.Timedelta(days=7)

        swly_val = find_closest_value(df, swly_date, max_days=7)
        next_val = find_closest_value(df, next_week_date, max_days=7)

        if swly_val is not None and swly_val > 0 and next_val is not None:
            forecast = (last_observed / swly_val) * next_val
        else:
            # Fallback: persistence
            forecast = last_observed
    else:
        # Long lag: exponentially-weighted multi-year seasonal average
        pairs = []  # list of (k, value)
        min_date = df["date"].min()

        k = 1
        while k <= 10:
            ref_k = target_end_date - pd.Timedelta(days=364 * k)

            # Stop if ref_k is more than 14 days before the earliest observation
            if (min_date - ref_k).days > 14:
                break

            date_diffs = (df["date"] - ref_k).abs()
            mask = date_diffs <= pd.Timedelta(days=14)

            if mask.any():
                idx = date_diffs[mask].idxmin()
                val_k = float(df.loc[idx, "admissions"])
                pairs.append((k, val_k))

            k += 1

        if not pairs:
            # Fallback: median of all admissions
            forecast = float(df["admissions"].median())
        else:
            # Compute exponentially weighted average
            weights = np.array([np.exp(-0.3 * k) for k, _ in pairs])
            values = np.array([val for _, val in pairs])

            denom = weights.sum()
            if denom == 0:
                forecast = float(df["admissions"].median())
            else:
                forecast = float(np.sum(weights * values) / denom)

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