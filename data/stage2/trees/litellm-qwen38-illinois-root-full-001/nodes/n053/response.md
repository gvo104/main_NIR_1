

```python
#!/usr/bin/env python3
"""
Exponential growth extrapolation for rising short-lag forecasting of weekly Illinois influenza hospital admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days > 28 (long-lag branch): use annual analogue logic from parent.
- If lag_days <= 28 (short-lag branch):
  - Take the last up-to-6 values from the history.
  - If fewer than 3 positive values available, use persistence.
  - Check if the last 3 values are strictly increasing (v[-1] > v[-2] > v[-3]).
  - If not strictly increasing, forecast = last_value (persistence).
  - If strictly increasing:
    - Fit linear regression of log(y+1) vs time index (0,1,2,...) using the last min(6, len) points.
    - If fitted slope <= 0 (growth rate b = exp(slope) <= 1.0), fall back to persistence.
    - Otherwise, extrapolate by weeks_ahead = lag_days / 7.
    - forecast = exp(predicted_log_value) - 1.
    - Cap forecast at 3 * last_value to prevent runaway.
- Clamp to max(0, forecast). If history is empty, forecast = 0.0.

This captures multiplicative growth dynamics of flu onset that are faster than what
a linear damped trend can represent. The exponential fit uses actual recent dynamics
rather than last year's shape, making it robust when this year's season differs.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback: empty history
    if len(df) == 0:
        forecast = 0.0
    else:
        last_observed_date = df["date"].iloc[-1]
        last_value = float(df["admissions"].iloc[-1])
        lag_days = (target_end_date - last_observed_date).days

        if lag_days <= 28:
            # Short-lag branch: exponential growth extrapolation
            v = df["admissions"].values
            n = len(v)

            if n < 3:
                forecast = last_value
            else:
                # Take last up-to-6 values
                n_use = min(6, n)
                recent = v[-n_use:].astype(float)

                # Check for fewer than 3 positive values
                if np.sum(recent > 0) < 3:
                    forecast = last_value
                else:
                    # Check if last 3 are strictly increasing
                    if recent[-1] > recent[-2] > recent[-3]:
                        # Fit linear regression of log(y+1) vs time index
                        t = np.arange(n_use, dtype=float)
                        y_log = np.log(recent + 1.0)

                        # Linear regression: y_log = intercept + slope * t
                        slope, intercept = np.polyfit(t, y_log, 1)

                        if slope <= 0:
                            # Growth rate b = exp(slope) <= 1.0, fall back to persistence
                            forecast = last_value
                        else:
                            # Extrapolate
                            weeks_ahead = lag_days / 7.0
                            t_pred = (n_use - 1) + weeks_ahead
                            predicted_log = intercept + slope * t_pred
                            forecast = np.exp(predicted_log) - 1.0

                            # Cap at 3 * last_value
                            forecast = min(forecast, 3.0 * last_value)
                    else:
                        forecast = last_value
        else:
            # Long-lag branch: annual analogue logic (same as parent)
            anchor = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - anchor).abs()

            forecast = None

            # Try ±7 days first
            mask_7 = date_diffs <= pd.Timedelta(days=7)
            if mask_7.any():
                candidates = df[mask_7]
                closest_idx = (candidates["date"] - anchor).abs().idxmin()
                forecast = float(df.loc[closest_idx, "admissions"])
            else:
                # Try ±14 days
                mask_14 = date_diffs <= pd.Timedelta(days=14)
                if mask_14.any():
                    candidates = df[mask_14]
                    closest_idx = (candidates["date"] - anchor).abs().idxmin()
                    forecast = float(df.loc[closest_idx, "admissions"])
                else:
                    # Fallback: median of observations in the same month of the prior year
                    target_month = target_end_date.month
                    prior_year = target_end_date.year - 1

                    month_mask = (df["date"].dt.month == target_month) & (
                        df["date"].dt.year == prior_year
                    )
                    if month_mask.any():
                        forecast = float(df.loc[month_mask, "admissions"].median())
                    else:
                        # Last resort: overall median
                        forecast = float(df["admissions"].median())

    # Clamp to nonnegative
    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```