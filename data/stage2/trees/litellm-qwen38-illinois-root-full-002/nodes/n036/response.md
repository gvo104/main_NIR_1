

```python
"""
Damped Seasonal Ratio for Short Lag.

Mechanism:
- For target_lag_days <= 30 (short lag):
  1. analogue_at_target = admissions of observation closest to (target_end_date - 365d)
  2. analogue_at_last = admissions of observation closest to (last_date - 365d)
  3. If analogue_at_last > 5:
       ratio = analogue_at_target / analogue_at_last
       prediction = last_obs * (1 + 0.5 * (ratio - 1))
     This is a 50% convex blend between persistence (last_obs) and the full
     seasonal ratio forecast (last_obs * ratio).
  4. If analogue_at_last <= 5:
       prediction = analogue_at_target (fallback for small denominator)

- For target_lag_days > 30 (long lag): unchanged from parent
  (peak-to-peak calibrated analogue).

- Clamp to max(0, prediction); if not finite, set to 0.0.

Rationale:
The full year-over-year ratio over-corrects on short-lag origins, inflating MAE
relative to the persistence baseline. Blending 50% with persistence reduces the
variance of the ratio estimate, particularly when the denominator is small or
the ratio is extreme, yielding lower MAE on origins where the seasonal shape
deviates from last year.

Check trace (n036):
  target_end_date=2024-11-23, last_date=2024-11-09, lag=14 days <= 30
  last_obs = 34
  analogue_at_target: closest to 2023-11-23 -> 2023-11-25 -> 102
  analogue_at_last: closest to 2023-11-09 -> 2023-11-11 -> 54
  ratio = 102/54 = 1.8889
  prediction = 34 * (1 + 0.5*(1.8889-1)) = 34 * 1.4444 = 49.11
  This lies strictly between persistence (34) and full ratio (64.2).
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
        # Short lag: damped seasonal ratio
        analogue_target_date = target_end_date - pd.Timedelta(days=365)
        analogue_last_date = last_date - pd.Timedelta(days=365)

        analogue_at_target = find_analogue(analogue_target_date)
        analogue_at_last = find_analogue(analogue_last_date)

        if analogue_at_last > 5:
            ratio = analogue_at_target / analogue_at_last
            prediction = last_obs * (1.0 + 0.5 * (ratio - 1.0))
        else:
            # Small denominator fallback
            prediction = analogue_at_target
    else:
        # Long lag (> 30 days): season-severity-calibrated analogue (parent logic)
        current_season_start = pd.Timestamp(year=last_date.year - 1, month=10, day=1)
        current_season_end = last_date

        last_year_season_start = current_season_start - pd.Timedelta(days=365)
        last_year_season_end = current_season_end - pd.Timedelta(days=365)

        current_season_mask = (df["date"] >= current_season_start) & (
            df["date"] <= current_season_end
        )
        last_year_mask = (df["date"] >= last_year_season_start) & (
            df["date"] <= last_year_season_end
        )

        current_season_rows = df[current_season_mask]
        last_year_rows = df[last_year_mask]

        if len(current_season_rows) > 0 and len(last_year_rows) > 0:
            current_peak = float(current_season_rows["admissions"].max())
            last_year_peak = float(last_year_rows["admissions"].max())
            if last_year_peak > 5:
                calibration = current_peak / last_year_peak
            else:
                calibration = 1.0
        else:
            calibration = 1.0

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