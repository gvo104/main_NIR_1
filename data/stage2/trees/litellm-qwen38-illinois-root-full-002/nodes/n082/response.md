

```python
"""
Linear trend extrapolation for short-lag, windowed annual analogue for long-lag.

Mechanism:
- Compute lag_days = (target_end_date - last_obs_date).days
- If lag_days <= 30 (short-lag):
    (1) Take the last min(6, n) observations.
    (2) Fit an OLS line of admissions vs. day-index (days from first of window).
    (3) Extrapolate to the day-index corresponding to target_end_date.
    (4) Floor at 0.
    Fallback: if n < 2, use the single last observation. If n == 0, prediction = 0.
- If lag_days > 30 (long-lag): windowed annual analogue (same as parent):
    (a) analogue_target = target_end_date - 365 days.
    (b) Find all observations within ±14 days of analogue_target.
    (c) If at least one exists, prediction = mean of those values.
    (d) If none, fall back to the single nearest observation to analogue_target.
    (e) If history is empty: prediction = 0.

Rationale: When recent observations show a clear directional trend (rising or falling
flu season), OLS extrapolation to target_end_date captures momentum that pure
persistence misses, reducing MAE on short-lag origins.

Control trace (sample n082):
- target_end_date = 2024-11-23, last obs = 2024-11-09, lag_days = 14 <= 30.
- Last 6 obs: dates 2024-10-05..2024-11-09, values [2,1,5,12,27,34].
- Day-indices from first (2024-10-05): [0,7,14,21,28,35].
- target day-index = 49. OLS slope=1.0, intercept=-4.0, prediction=45.0 > 34. ✓
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Load task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.to_datetime(task["target_end_date"])

    # Load history
    df = pd.read_csv("./input/history.csv")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    series = df.set_index("date")["admissions"].astype(float)

    # Fallback: empty series
    if len(series) == 0:
        prediction = 0.0
    else:
        last_obs_date = series.index[-1]
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 30:
            # Short-lag: linear trend extrapolation
            n = len(series)
            if n < 2:
                prediction = float(series.iloc[-1])
            else:
                # Take last min(6, n) observations
                window_size = min(6, n)
                recent = series.iloc[-window_size:]

                # Day-index: days from first observation in window
                first_date = recent.index[0]
                x = (recent.index - first_date).days.astype(float)
                y = recent.values

                # Target day-index
                x_target = (target_end_date - first_date).days

                # OLS: y = slope * x + intercept
                # Use numpy for robustness
                x_mean = x.mean()
                y_mean = y.mean()
                Sxx = np.sum((x - x_mean) ** 2)
                Sxy = np.sum((x - x_mean) * (y - y_mean))

                if Sxx == 0:
                    # All x values are the same (shouldn't happen with weekly data,
                    # but guard against it)
                    prediction = float(y[-1])
                else:
                    slope = Sxy / Sxx
                    intercept = y_mean - slope * x_mean
                    prediction = slope * x_target + intercept

        else:
            # Long-lag: windowed annual analogue
            analogue_target = target_end_date - pd.Timedelta(days=365)

            # Convert to numpy datetime64 for robust abs comparison
            idx_np = series.index.to_numpy()
            at_np = np.datetime64(analogue_target)
            window_mask = np.abs(idx_np - at_np) <= np.timedelta64(14, "D")
            window_values = series[window_mask]

            if len(window_values) >= 1:
                prediction = float(window_values.mean())
            else:
                # Fallback: single nearest observation to analogue_target
                idx = series.index.get_indexer([analogue_target], method="nearest")[0]
                if idx >= 0:
                    prediction = float(series.iloc[idx])
                else:
                    prediction = 0.0

    # Ensure nonnegative and finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```