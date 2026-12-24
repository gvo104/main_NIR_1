

```python
"""
Mean of last 3 observations for short-lag weekly NY influenza admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 60 (short-lag):
    a. If len(df) >= 3: forecast = mean of the last 3 admissions values.
    b. If 1 <= len(df) < 3: forecast = mean of all available admissions.
    c. If len(df) == 0: forecast = 0.0.
- If lag_days > 60 (long-lag): use the annual analogue logic with a windowed
  mean around analogue_date (target_end_date - 364 days) with fallback hierarchy:
    1. Mean of all observations with dates in [analogue_date - 14d, analogue_date + 14d]
    2. If none, closest single observation within ±28 days of analogue_date
    3. If none, median of observations in the same calendar month of the previous year
    4. If none, median of observations in the same calendar month (any year)
    5. If none, median of all available observations
- Clamp forecast to >= 0. Write to ./working/prediction.json.

Deviation from parent: The parent used pure persistence (last observed value)
for the short-lag branch. This implementation replaces that with the mean of
the last 3 observations, which reduces sensitivity to single-week spikes or
dips while retaining responsiveness to the seasonal trend. This should lower
MAE on short-lag origins where the last value is an outlier relative to the
recent 2-3 week trend.
"""

import json
import os
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.to_datetime(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback for empty history (should not occur per spec)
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
        # Short-lag: mean of last 3 observations (or all if fewer than 3)
        if len(df) >= 3:
            forecast = float(df["admissions"].iloc[-3:].mean())
        else:
            forecast = float(df["admissions"].mean())
    else:
        # Long-lag: Annual analogue with windowed mean and fallback hierarchy
        analogue_date = target_end_date - pd.Timedelta(days=364)

        forecast = None

        # Step 1: mean of all observations within ±14 days of analogue_date
        window_start = analogue_date - pd.Timedelta(days=14)
        window_end = analogue_date + pd.Timedelta(days=14)
        mask_14 = (df["date"] >= window_start) & (df["date"] <= window_end)
        if mask_14.any():
            forecast = float(df.loc[mask_14, "admissions"].mean())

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
    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```