

```python
"""
Revert long-lag to closest single observation for weekly NY influenza admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 60: use persistence (last observed admissions value).
- If lag_days > 60:
  1. Compute analogue_date = target_end_date - 364 days.
  2. Find the single observation in history whose date is closest to
     analogue_date (minimum absolute day difference). Use its admissions
     value directly as the forecast.
  3. Fallback: if no observation exists within ±90 days of analogue_date,
     use the median of all observations.
  4. Clamp forecast to >= 0.

This reverts the parent's windowed mean (±14 days) and peak-ratio scaling
in the long-lag branch, based on evidence that the closest single observation
(n004, MAE 349.74) outperformed both the windowed mean (n011, MAE 351.93)
and the parent's windowed mean + scaling (MAE 351.24). The improvement came
entirely from the 7 long-lag origins where the windowed mean crossed different
parts of the seasonal curve, adding variance without reducing error.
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
        # Persistence: last observed value is the forecast
        forecast = float(df["admissions"].iloc[-1])
    else:
        # Long-lag branch: closest single observation to annual analogue date
        analogue_date = target_end_date - pd.Timedelta(days=364)

        # Find the single observation closest to analogue_date
        date_diffs = (df["date"] - analogue_date).abs()
        closest_idx = date_diffs.idxmin()
        closest_diff_days = date_diffs.loc[closest_idx].days

        if closest_diff_days <= 90:
            # Use the closest observation's value directly
            forecast = float(df["admissions"].loc[closest_idx])
        else:
            # Fallback: no observation within ±90 days of analogue_date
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