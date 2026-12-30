

```python
"""
Damped trend extrapolation for short-lag origins and multi-year seasonal
average for long-lag origins in weekly Illinois influenza hospital admissions
forecasting.

Mechanism:
  - Compute target_lag_days = (target_end_date - last_observation_date).days.
  - If target_lag_days <= 28: damped linear trend extrapolation.
    (1) Take the last min(6, n) observations from history.
    (2) If n < 3, fall back to persistence (last value).
    (3) Fit a simple linear regression with x = week index (0, 1, 2, ...)
        and y = admissions.
    (4) Compute slope from the regression.
    (5) steps_ahead = (target_end_date - last_obs_date).days / 7.
    (6) prediction = last_value + 0.85 * slope * steps_ahead.
    (7) Clamp to max(0, prediction).
    Rationale: during flu season growth or decline phases, a damped linear
    trend captures directional movement better than persistence.
  - If target_lag_days > 28: multi-year seasonal average.
    For k in {1, 2, 3}: compute anchor = target_end_date - k*365 days.
    Find all observations within ±14 days of each anchor and collect their
    values. Prediction = mean of all collected values across all years.
  - Fallback (no observations found within any ±14-day window): median of
    observations in the same calendar month ±1.
  - If history is empty: prediction = 0.

Applicability:
  - Short-lag origins (lag ≤ 28 days): damped trend captures the current
    trajectory (rising or falling) during active flu seasons.
  - Long-lag origins (lag > 28 days): multi-year seasonal average leverages
    annual periodicity with reduced variance from averaging across years.

Deviation note:
  - The 0.85 damping factor prevents over-extrapolation when the trend is
    steep or noisy, which is important for weekly influenza data where
    trends can reverse quickly.
  - With weekly data and a ±14-day window, typically 3-4 observations per
    year are captured for the seasonal average. Averaging across all years
    and all qualifying observations provides a robust local seasonal estimate.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    if n_rows == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_obs_date).days

        if target_lag_days <= 28:
            # Damped linear trend extrapolation
            if n_rows < 3:
                # Fallback: persistence
                prediction = float(df["admissions"].iloc[-1])
            else:
                # Take last min(6, n) observations
                window_size = min(6, n_rows)
                recent = df.iloc[-window_size:].reset_index(drop=True)
                y = recent["admissions"].values.astype(float)
                x = np.arange(window_size, dtype=float)

                # Fit linear regression: y = intercept + slope * x
                slope, intercept = np.polyfit(x, y, 1)

                # steps_ahead in weeks
                steps_ahead = (target_end_date - last_obs_date).days / 7.0

                # Damped trend extrapolation
                last_value = y[-1]
                prediction = last_value + 0.85 * slope * steps_ahead

                # Clamp to nonnegative
                prediction = max(0.0, prediction)
        else:
            # Long-lag: multi-year seasonal average
            collected_values = []
            for k in range(1, 4):  # k = 1, 2, 3 years back
                anchor = target_end_date - pd.Timedelta(days=k * 365)
                date_diffs = (df["date"] - anchor).abs()
                mask = date_diffs <= pd.Timedelta(days=14)
                if mask.sum() > 0:
                    collected_values.extend(df.loc[mask, "admissions"].tolist())

            if len(collected_values) > 0:
                prediction = float(np.mean(collected_values))
            else:
                # Fallback: median of observations in same calendar month ±1
                target_month = target_end_date.month
                months_in_range = {
                    ((target_month - 1) % 12) + 1,
                    target_month,
                    ((target_month + 1) % 12) + 1,
                }
                mask = df["date"].dt.month.isin(months_in_range)
                if mask.sum() > 0:
                    prediction = float(df.loc[mask, "admissions"].median())
                else:
                    prediction = float(df["admissions"].median())

    # Ensure finite and nonnegative
    if not np.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```