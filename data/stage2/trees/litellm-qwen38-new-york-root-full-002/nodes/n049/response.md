

```python
"""
Window-averaged annual analogue for long-lag, damped trend for short-lag.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 60: use damped linear extrapolation (unchanged from parent):
    forecast = last + 0.5 * (last - second_to_last)
  This captures week-over-week momentum with damping to prevent overshooting.
- If lag_days > 60: use window-averaged annual analogue:
    target_minus_1yr = target_end_date - 364 days
    Step 1: mean of all observations within +/-14 days of target_minus_1yr
    Step 2: mean of all observations within +/-28 days of target_minus_1yr
    Step 3: median of observations in same calendar month, previous year
    Step 4: median of observations in same calendar month, any year
    Step 5: median of all observations

Deviation from parent: The parent's long-lag branch selects the single closest
observation to target_end_date - 364d. This implementation instead averages
all observations within a +/-14-day window around that date, reducing the
impact of single-week noise. If no observations fall in the +/-14 window,
it expands to +/-28. This is expected to reduce MAE on long-lag origins
where weekly variability in the seasonal reference is significant.

Control check (long_lag case):
- target_end_date = 2024-11-16, last obs = 2024-04-27, lag = 203 > 60
- target_minus_1yr = 2023-11-18
- Observations within +/-14 days of 2023-11-18 (i.e., 2023-11-04 to 2023-12-02)
  are averaged. The value at 2023-11-18 is 123; neighboring weeks may shift
  the mean slightly. Expected forecast in range 100-150.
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
        # Short-lag: damped linear extrapolation (unchanged from parent)
        if len(df) >= 2:
            last = float(df["admissions"].iloc[-1])
            second_to_last = float(df["admissions"].iloc[-2])
            forecast = last + 0.5 * (last - second_to_last)
        else:
            forecast = float(df["admissions"].iloc[-1])
    else:
        # Long-lag: window-averaged annual analogue
        target_minus_1yr = target_end_date - pd.Timedelta(days=364)
        date_diff = (df["date"] - target_minus_1yr).abs()

        forecast = None

        # Step 1: mean of all observations within +/-14 days
        mask_14 = date_diff <= pd.Timedelta(days=14)
        if mask_14.any():
            forecast = float(df.loc[mask_14, "admissions"].mean())

        # Step 2: mean of all observations within +/-28 days
        if forecast is None:
            mask_28 = date_diff <= pd.Timedelta(days=28)
            if mask_28.any():
                forecast = float(df.loc[mask_28, "admissions"].mean())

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