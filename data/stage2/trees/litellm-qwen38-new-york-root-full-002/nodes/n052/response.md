

```python
"""
Persistence/annual-analogue lag switch for weekly NY influenza admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 60 (short-lag): forecast = admissions of the last row (pure persistence).
- If lag_days > 60 (long-lag): use annual analogue with fallback hierarchy:
    1. Admissions value exactly at analogue_date (target_end_date - 364 days) if present
    2. Closest single observation within ±28 days of analogue_date
    3. Median of observations in the same calendar month of the previous year
    4. Median of observations in the same calendar month (any year)
    5. Median of all available observations
- Clamp forecast to >= 0; if not finite use 0.0. Write to ./working/prediction.json.

Deviation from parent: The parent used mean of last 3 observations for the
short-lag branch, which attenuates recent sharp increases (e.g., 2024-11-09
value of 55 vs last-3 mean of 22.33). This implementation restores pure
persistence (last observed value) for lag <= 60, which better captures the
current seasonal state when the latest observation is close to the target
date. For long-lag origins, the annual analogue logic uses an exact-date
match first, then closest within 28 days, then month medians as fallbacks.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.to_datetime(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback for empty history
    if df.empty:
        forecast = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": forecast}, f)
        return

    # Compute lag: how many days between the last observed date and target_end_date
    last_observed_date = df["date"].iloc[-1]
    lag_days = (target_end_date - last_observed_date).days

    if lag_days <= 60:
        # Short-lag: pure persistence (last observed value)
        forecast = float(df["admissions"].iloc[-1])
    else:
        # Long-lag: Annual analogue with fallback hierarchy
        analogue_date = target_end_date - pd.Timedelta(days=364)

        forecast = None

        # Step 1: exact match at analogue_date
        exact_mask = df["date"] == analogue_date
        if exact_mask.any():
            forecast = float(df.loc[exact_mask, "admissions"].iloc[0])

        # Step 2: closest single observation within ±28 days
        if forecast is None:
            mask_28 = (df["date"] >= analogue_date - pd.Timedelta(days=28)) & (
                df["date"] <= analogue_date + pd.Timedelta(days=28)
            )
            if mask_28.any():
                candidates = df[mask_28].copy()
                candidates["diff"] = (candidates["date"] - analogue_date).abs()
                closest = candidates.loc[candidates["diff"].idxmin()]
                forecast = float(closest["admissions"])

        # Step 3: median of same calendar month in the previous year
        if forecast is None:
            target_month = target_end_date.month
            prev_year = target_end_date.year - 1
            mask_month_prev = (df["date"].dt.month == target_month) & (
                df["date"].dt.year == prev_year
            )
            if mask_month_prev.any():
                forecast = float(df.loc[mask_month_prev, "admissions"].median())

        # Step 4: median of same calendar month (any year)
        if forecast is None:
            mask_month = df["date"].dt.month == target_end_date.month
            if mask_month.any():
                forecast = float(df.loc[mask_month, "admissions"].median())

        # Step 5: median of all observations
        if forecast is None:
            forecast = float(df["admissions"].median())

    # Ensure nonnegative and finite
    if not np.isfinite(forecast):
        forecast = 0.0
    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```