

```python
"""
Seasonal acceleration ratio for short-lag forecasting of NY influenza hospital admissions.

Mechanism:
- For short-lag origins (lag_days <= 28):
  1. Compute ref = target_end_date - 364 days (same calendar week last year).
  2. Find row closest to ref within ±14 days → seasonal_target.
  3. Find row closest to ref - 14 days within ±14 days → seasonal_prior.
  4. If both found and seasonal_prior > 0: ratio = seasonal_target / seasonal_prior;
     forecast = last_obs × ratio.
  5. If seasonal_prior is 0 or either row missing: fallback to persistence (last_obs).
- For long-lag origins (lag_days > 28):
  1. Compute ref = target_end_date - 364 days.
  2. Select all rows within ±21 days of ref.
  3. If no rows: fallback to median of all admissions.
  4. If one row: use its value directly.
  5. If multiple rows: exponential decay weighted average.

Applicability: In the short-lag case, flu admissions often accelerate rapidly during
the November-December season. The ratio of last year's target-week value to last
year's value two weeks prior captures the expected growth rate. Multiplying the
current last observation by this ratio adjusts for seasonal acceleration that
persistence misses.

Deviation from parent: The parent uses pure persistence for short-lag origins.
This direction replaces persistence with a seasonal acceleration ratio when the
required historical rows are available, while retaining the parent's weighted
multi-week seasonal reference for long-lag origins.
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
        # Short lag: seasonal acceleration ratio
        last_obs = float(df["admissions"].iloc[-1])
        ref = target_end_date - pd.Timedelta(days=364)
        ref_prior = ref - pd.Timedelta(days=14)

        # Find row closest to ref within ±14 days
        date_diffs_target = (df["date"] - ref).abs()
        mask_target = date_diffs_target <= pd.Timedelta(days=14)
        candidates_target = df[mask_target]

        # Find row closest to ref_prior within ±14 days
        date_diffs_prior = (df["date"] - ref_prior).abs()
        mask_prior = date_diffs_prior <= pd.Timedelta(days=14)
        candidates_prior = df[mask_prior]

        if len(candidates_target) > 0 and len(candidates_prior) > 0:
            # Get the closest row to ref
            idx_target = date_diffs_target[mask_target].idxmin()
            seasonal_target = float(df.loc[idx_target, "admissions"])

            # Get the closest row to ref_prior
            idx_prior = date_diffs_prior[mask_prior].idxmin()
            seasonal_prior = float(df.loc[idx_prior, "admissions"])

            if seasonal_prior > 0:
                ratio = seasonal_target / seasonal_prior
                forecast = last_obs * ratio
            else:
                # seasonal_prior is 0: fallback to persistence
                forecast = last_obs
        else:
            # Either row missing: fallback to persistence
            forecast = last_obs
    else:
        # Long lag: weighted multi-week seasonal reference
        ref = target_end_date - pd.Timedelta(days=364)

        date_diffs = (df["date"] - ref).abs()
        mask = date_diffs <= pd.Timedelta(days=21)
        selected = df[mask]

        if len(selected) == 0:
            # Fallback: overall median
            forecast = float(df["admissions"].median())
        elif len(selected) == 1:
            # Single row: use its value directly
            forecast = float(selected["admissions"].iloc[0])
        else:
            # Multiple rows: exponential decay weighted average
            distances = (selected["date"] - ref).abs().dt.total_seconds() / 86400.0
            weights = np.exp(-distances / 7.0)
            forecast = float(
                np.sum(weights * selected["admissions"].values) / np.sum(weights)
            )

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