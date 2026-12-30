

```python
"""
Persistence Short-Lag with Peak-Calibrated Long-Lag.

Mechanism:
- For target_lag_days <= 30 (short lag): prediction = last_obs (pure persistence).
  Rationale: the seasonal ratio adjustment around last_obs adds noise and hurts
  accuracy for origins where the last observation is recent.

- For target_lag_days > 30 (long lag):
  1. Current season window: [Oct 1 of (last_date.year - 1), last_date]
  2. Last-year season window: same window shifted back 365 days
  3. current_peak = max(admissions) in current_season_rows
     last_peak = max(admissions) in last_year_season_rows
  4. If last_peak > 5: calibration = current_peak / last_peak; else 1.0
  5. If either window has zero rows: calibration = 1.0
  6. analogue_at_target = admissions of row closest to (target_end_date - 365d)
  7. prediction = analogue_at_target * calibration

- Clamp to max(0, prediction); if not finite, set to 0.0.

Rationale: n000 (persistence) scored 275.23, 8 points better than the parent
(283.10). n017 (peak-calibrated long-lag) scored 281.26, 1.84 points better
than the parent's mean-calibrated long-lag. Combining the best mechanism per
regime should reduce overall MAE below both.

Check trace (n076):
  target_end_date=2024-11-23, last_date=2024-11-09, lag=14 days <= 30
  Branch: short lag -> prediction = last_obs = 34.0
"""

import json
import os

import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    last_date = df["date"].iloc[-1]
    last_obs = float(df["admissions"].iloc[-1])

    target_lag_days = (target_end_date - last_date).days

    def find_analogue(target_date):
        """Return the admission value of the observation closest to target_date."""
        date_diffs = (df["date"] - target_date).abs()
        idx = date_diffs.idxmin()
        return float(df["admissions"].iloc[idx])

    if target_lag_days <= 30:
        # Short lag: pure persistence
        prediction = last_obs
    else:
        # Long lag (> 30 days): peak-calibrated season ratio
        # Define current season window: Oct 1 of (last_date.year - 1) through last_date
        current_season_start = pd.Timestamp(year=last_date.year - 1, month=10, day=1)
        current_season_end = last_date

        # Define last-year season window: same window shifted back 365 days
        last_year_season_start = current_season_start - pd.Timedelta(days=365)
        last_year_season_end = current_season_end - pd.Timedelta(days=365)

        # Filter rows in each window
        current_season_mask = (df["date"] >= current_season_start) & (
            df["date"] <= current_season_end
        )
        last_year_mask = (df["date"] >= last_year_season_start) & (
            df["date"] <= last_year_season_end
        )

        current_season_rows = df[current_season_mask]
        last_year_rows = df[last_year_mask]

        # Compute calibration factor from peak-of-season ratio
        if len(current_season_rows) > 0 and len(last_year_rows) > 0:
            current_peak = float(current_season_rows["admissions"].max())
            last_peak = float(last_year_rows["admissions"].max())
            if last_peak > 5:
                calibration = current_peak / last_peak
            else:
                calibration = 1.0
        else:
            # Fallback: either season window has no rows
            calibration = 1.0

        # Annual analogue at target date
        analogue_target_date = target_end_date - pd.Timedelta(days=365)
        analogue_at_target = find_analogue(analogue_target_date)

        prediction = analogue_at_target * calibration

    # Ensure finite and nonnegative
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