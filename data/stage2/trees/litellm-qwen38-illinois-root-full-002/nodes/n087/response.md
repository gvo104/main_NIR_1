

```python
"""
Analogue window average for long-lag origins, pure persistence for short-lag origins.

Mechanism:
  1. Load history.csv and task.json. Parse dates, sort by date.
  2. Compute gap_days = (target_end_date - last_observation_date).days.
  3. If gap_days <= 21: prediction = last observation (pure persistence).
  4. If gap_days > 21:
     a. analogue_date = target_end_date - 364 days.
     b. Select all rows where |row_date - analogue_date| <= 14 days.
     c. If at least one row selected: prediction = mean of their admissions.
     d. If no rows in window: fall back to single nearest observation (parent behavior,
        only if within ±7 days).
     e. If still none: fall back to persistence.
  5. Clip to max(0, prediction); if non-finite, set to 0.

Rationale:
  In the long-lag case, a single point is a noisy estimate of the seasonal level.
  A ±14-day window average (covering ~3 weekly observations) reduces variance and
  is more robust. The parent's single-point analogue within ±7 days is replaced by
  this window mean, which should improve MAE on the 7 long-lag origins.

Check trace (sample n087):
  target_end_date = 2024-11-16, last_obs = 2024-04-27, gap_days = 203 > 21.
  analogue_date = 2024-11-16 - 364d = 2023-11-18.
  Window ±14d includes 2023-11-04, 2023-11-11, 2023-11-18, 2023-11-25, 2023-12-02.
  At minimum 2023-11-11, 2023-11-18 (72), 2023-11-25 are present → mean near 72.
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

    # Load and prepare history
    df = pd.read_csv("./input/history.csv")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    series = df.set_index("date")["admissions"].astype(float)

    if len(series) == 0:
        prediction = 0.0
    else:
        # Compute gap between last observation and target
        gap_days = (target_end_date - series.index[-1]).days

        if gap_days <= 21:
            # Short-lag: pure persistence
            prediction = float(series.iloc[-1])
        else:
            # Long-lag: analogue window average
            analogue_date = target_end_date - pd.Timedelta(days=364)

            # Select all rows within ±14 days of analogue_date
            mask = (series.index - analogue_date).abs() <= pd.Timedelta(days=14)
            window = series[mask]

            if len(window) > 0:
                prediction = float(window.mean())
            else:
                # Fallback: single nearest observation (parent behavior)
                idx = series.index.get_indexer([analogue_date], method="nearest")[0]
                if idx >= 0 and abs((series.index[idx] - analogue_date).days) <= 7:
                    prediction = float(series.iloc[idx])
                else:
                    # Final fallback: persistence
                    prediction = float(series.iloc[-1])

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