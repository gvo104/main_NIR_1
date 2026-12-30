

```python
"""
Ratio-adjusted annual analogue for short-lag, windowed annual analogue for long-lag.

Mechanism:
- Compute lag_days = (target_end_date - last_obs_date).days
- If lag_days <= 30 (short-lag):
  (a) Find observation nearest to (last_obs_date - 365 days) -> base_last_year
  (b) Find observation nearest to (target_end_date - 365 days) -> analogue
  (c) If base_last_year >= 10: ratio = last_obs_value / base_last_year; prediction = analogue * ratio
  (d) Else: prediction = last_obs_value (persistence fallback when denominator too small)
  (e) Cap: prediction = min(prediction, max(last_obs_value, analogue)) to prevent the
      ratio from inflating the prediction beyond what is supported by either the current
      level or last year's level at the same point in the season.
  (f) Floor: prediction = max(prediction, 0.0)
- If lag_days > 30 (long-lag):
  Use windowed annual analogue: average of observations within +/-14 days of (target_end_date - 365).
  Fallback to nearest single observation if window is empty; fallback to 0 if no history.

Deviations from parent (n039): The cap is reverted from min(prediction, 3.0 * max(analogue, 1.0))
to min(prediction, max(last_obs_value, analogue)), matching n018's tighter bound. The looser 3x
cap in n039 allowed over-prediction on origins where the ratio-adjusted value exceeded the true
target. The tighter cap provides a natural upper bound that prevents the ratio from inflating
the prediction beyond what is supported by either the current level or last year's level at the
same point in the season.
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

    if len(series) == 0:
        prediction = 0.0
    else:
        last_obs_date = series.index[-1]
        last_obs_value = float(series.iloc[-1])
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 30:
            # Short-lag: ratio-adjusted annual analogue
            # (a) base_last_year: observation nearest to last_obs_date - 365 days
            base_target = last_obs_date - pd.Timedelta(days=365)
            base_idx = series.index.get_indexer([base_target], method="nearest")[0]
            base_last_year = float(series.iloc[base_idx])

            # (b) analogue: observation nearest to target_end_date - 365 days
            analogue_target = target_end_date - pd.Timedelta(days=365)
            analogue_idx = series.index.get_indexer(
                [analogue_target], method="nearest"
            )[0]
            analogue = float(series.iloc[analogue_idx])

            # (c) or (d): compute prediction
            if base_last_year >= 10:
                ratio = last_obs_value / base_last_year
                prediction = analogue * ratio
            else:
                # Denominator too small, fallback to persistence
                prediction = last_obs_value

            # (e) Cap: tighter bound from n018 - max of current level and last year's level
            prediction = min(prediction, max(last_obs_value, analogue))
            # (f) Floor
            prediction = max(prediction, 0.0)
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
                # Fallback to nearest single observation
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