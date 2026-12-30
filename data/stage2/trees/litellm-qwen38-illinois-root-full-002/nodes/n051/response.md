

```python
"""
Proximity- and recency-weighted seasonal average for long-lag origins,
combined with damped trend extrapolation for short-lag origins, for
weekly Illinois influenza hospital admissions forecasting.

Mechanism:
  - Compute target_lag_days = (target_end_date - last_observation_date).days.
  - If target_lag_days <= 28: damped linear trend extrapolation (same as parent).
    (1) Take the last min(6, n) observations from history.
    (2) If n < 3, fall back to persistence (last value).
    (3) Fit a simple linear regression with x = week index (0, 1, 2, ...)
        and y = admissions.
    (4) Compute slope from the regression.
    (5) steps_ahead = (target_end_date - last_obs_date).days / 7.
    (6) prediction = last_value + 0.85 * slope * steps_ahead.
    (7) Clamp to max(0, prediction).
  - If target_lag_days > 28: proximity- and recency-weighted seasonal average.
    For k in {1, 2, 3}: anchor = target_end_date - k*365 days.
    Find all observations within ±21 days of each anchor.
    For each qualifying observation, compute:
      weight = (1 - |date_diff_days| / 21.0) * (0.7 ** (k - 1))
    prediction = sum(weight_i * value_i) / sum(weight_i)
    Fallback if no observations found in any window: median of all history.
  - If history is empty: prediction = 0.

Deviation from parent:
  - The long-lag branch now uses a ±21-day window (instead of ±14 days)
    with linear proximity weighting and geometric recency weighting.
  - This gives higher weight to observations closer to the seasonal anchor
    and to more recent years, reducing the influence of off-season
    observations and older years that may not reflect current patterns.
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
                prediction = float(df["admissions"].iloc[-1])
            else:
                window_size = min(6, n_rows)
                recent = df.iloc[-window_size:].reset_index(drop=True)
                y = recent["admissions"].values.astype(float)
                x = np.arange(window_size, dtype=float)

                slope, intercept = np.polyfit(x, y, 1)

                steps_ahead = (target_end_date - last_obs_date).days / 7.0

                last_value = y[-1]
                prediction = last_value + 0.85 * slope * steps_ahead

                prediction = max(0.0, prediction)
        else:
            # Long-lag: proximity- and recency-weighted seasonal average
            total_weight = 0.0
            weighted_sum = 0.0

            for k in range(1, 4):  # k = 1, 2, 3 years back
                anchor = target_end_date - pd.Timedelta(days=k * 365)
                date_diffs_days = (df["date"] - anchor).dt.days
                abs_diffs = date_diffs_days.abs()
                mask = abs_diffs <= 21

                if mask.sum() > 0:
                    for idx in df.index[mask]:
                        diff = abs(int(date_diffs_days[idx]))
                        proximity_weight = 1.0 - diff / 21.0
                        recency_weight = 0.7 ** (k - 1)
                        w = proximity_weight * recency_weight
                        weighted_sum += w * float(df.loc[idx, "admissions"])
                        total_weight += w

            if total_weight > 0:
                prediction = weighted_sum / total_weight
            else:
                # Fallback: median of all history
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