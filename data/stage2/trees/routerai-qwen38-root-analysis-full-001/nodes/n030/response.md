```python
"""
Seasonal ratio adjustment for short-lag origins.

Mechanism:
- Compute lag_days = (target_end_date - last_obs_date).days
- If lag_days <= 28: Use seasonal ratio adjustment.
  - seasonal_last_date = last_obs_date - 364 days
  - seasonal_target_date = target_end_date - 364 days
  - v1 = observation closest to seasonal_last_date (within 21 days)
  - v2 = observation closest to seasonal_target_date (within 21 days)
  - If v1 > 0 and v2 found: ratio = v2/v1, clipped to [0.2, 5]
    prediction = last_obs_value * ratio
  - Fallback: persistence (last_obs_value) if v1 not found, v1 == 0, or v2 not found
- If lag_days > 28: Use seasonal naive (same as parent).

Applicability: For the 28 short-lag origins (14-day lag), this captures
seasonal acceleration/deceleration that pure persistence misses.
For long-lag origins, the seasonal naive approach anchors to the correct
seasonal level.

Deviation: None. Implements the direction as specified.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_obs(df, target_date, max_days=21):
    """Find the observation in df closest to target_date within max_days.
    Returns the admissions value or None if no observation is within range."""
    date_diff = (df["date"] - target_date).abs()
    within = date_diff <= pd.Timedelta(days=max_days)
    if not within.any():
        return None
    candidates = df[within]
    min_diff = (candidates["date"] - target_date).abs().min()
    closest = candidates[(candidates["date"] - target_date).abs() == min_diff]
    return float(closest["admissions"].iloc[0])


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        last_obs_value = float(df["admissions"].iloc[-1])
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28:
            # Seasonal ratio adjustment for short-lag origins
            seasonal_last_date = last_obs_date - pd.Timedelta(days=364)
            seasonal_target_date = target_end_date - pd.Timedelta(days=364)

            v1 = find_closest_obs(df, seasonal_last_date, max_days=21)
            v2 = find_closest_obs(df, seasonal_target_date, max_days=21)

            if v1 is not None and v1 > 0 and v2 is not None:
                ratio = v2 / v1
                ratio = float(np.clip(ratio, 0.2, 5.0))
                prediction = last_obs_value * ratio
            else:
                # Fallback: persistence
                prediction = last_obs_value
        else:
            # Seasonal naive for long-lag origins (parent logic)
            seasonal_date = target_end_date - pd.Timedelta(days=364)
            date_diff = (df["date"] - seasonal_date).abs()

            within_14 = date_diff <= pd.Timedelta(days=14)
            if within_14.any():
                candidates = df[within_14]
                min_diff = (candidates["date"] - seasonal_date).abs().min()
                closest = candidates[
                    (candidates["date"] - seasonal_date).abs() == min_diff
                ]
                prediction = float(closest["admissions"].iloc[0])
            else:
                within_28 = date_diff <= pd.Timedelta(days=28)
                if within_28.any():
                    candidates = df[within_28]
                    min_diff = (candidates["date"] - seasonal_date).abs().min()
                    closest = candidates[
                        (candidates["date"] - seasonal_date).abs() == min_diff
                    ]
                    prediction = float(closest["admissions"].iloc[0])
                else:
                    # Fallback: mean of observations in same month ± 1 month
                    target_month = target_end_date.month
                    valid_months = set()
                    for dm in [-1, 0, 1]:
                        m = (target_month - 1 + dm) % 12 + 1
                        valid_months.add(m)

                    month_mask = df["date"].dt.month.isin(valid_months)
                    if month_mask.any():
                        prediction = float(df.loc[month_mask, "admissions"].mean())
                    else:
                        # Overall mean
                        prediction = float(df["admissions"].mean())

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```