

```python
"""
Sum-based shape ratio for short-lag, windowed annual analogue for long-lag.

Mechanism:
- Compute lag_days = (target_end_date - last_obs_date).days
- If lag_days <= 30 (short-lag):
  (1) Take the last min(4, n) observations.
  (2) For each, find the observation nearest to (date - 365 days) in the full history.
  (3) sum_current = sum of the last 4 obs values.
  (4) sum_last_year = sum of the 4 corresponding last-year values.
  (5) If sum_last_year < 10, fall back to persistence (last_obs_value).
  (6) shape_ratio = sum_current / sum_last_year.
  (7) analogue = observation nearest to (target_end_date - 365 days).
  (8) prediction = shape_ratio * analogue.
  (9) Clip prediction to [0, 5.0 * analogue].
- If lag_days > 30 (long-lag):
  Use windowed annual analogue (mean of observations within +/-14 days of
  target_end_date - 365). Fallback to nearest single observation if window is empty.

Fallback: if history has fewer than 8 rows, output 0.
If get_indexer returns -1 for any lookup, skip that point; if all skipped, use persistence.

Deviations from plan: None. The implementation follows the direction exactly.
The key improvement over the parent is replacing the trend-extrapolated point-by-point
ratio (which overfits to weekly noise with only 2-4 data points) with a single
sum-based ratio that averages out weekly fluctuations while capturing the overall
level difference between seasons.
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

    if len(series) < 8:
        prediction = 0.0
    else:
        last_obs_date = series.index[-1]
        last_obs_value = float(series.iloc[-1])
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 30:
            # Short-lag: sum-based shape ratio
            n_recent = min(4, len(series))
            recent = series.iloc[-n_recent:]

            # Steps (b): For each recent obs, find nearest to (date - 365)
            sum_current = 0.0
            sum_last_year = 0.0
            valid_count = 0

            for i in range(n_recent):
                obs_date = recent.index[i]
                obs_value = float(recent.iloc[i])
                year_ago_target = obs_date - pd.Timedelta(days=365)
                idx = series.index.get_indexer([year_ago_target], method="nearest")[0]
                if idx >= 0:
                    base_value = float(series.iloc[idx])
                    sum_current += obs_value
                    sum_last_year += base_value
                    valid_count += 1

            if valid_count == 0:
                # All lookups failed, use persistence
                prediction = last_obs_value
            elif sum_last_year < 10:
                # Fall back to persistence
                prediction = last_obs_value
            else:
                # Step (f): shape_ratio
                shape_ratio = sum_current / sum_last_year

                # Step (g): analogue
                analogue_target = target_end_date - pd.Timedelta(days=365)
                analogue_idx = series.index.get_indexer(
                    [analogue_target], method="nearest"
                )[0]
                if analogue_idx >= 0:
                    analogue = float(series.iloc[analogue_idx])
                else:
                    analogue = 0.0

                # Step (h): prediction
                prediction = shape_ratio * analogue

                # Step (i): Clip to [0, 5.0 * analogue]
                prediction = max(0.0, min(prediction, 5.0 * analogue))

        else:
            # Long-lag: windowed annual analogue
            analogue_target = target_end_date - pd.Timedelta(days=365)
            window_start = analogue_target - pd.Timedelta(days=14)
            window_end = analogue_target + pd.Timedelta(days=14)

            mask = (series.index >= window_start) & (series.index <= window_end)
            windowed = series[mask]

            if len(windowed) > 0:
                prediction = float(windowed.mean())
            else:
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