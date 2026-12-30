

```python
"""
Ratio-Magnitude-Adaptive Damping for Short Lag.

Mechanism:
- For target_lag_days <= 30 (short lag):
  1. analogue_at_target = admissions of observation closest to (target_end_date - 365d)
  2. analogue_at_last = admissions of observation closest to (last_date - 365d)
  3. If analogue_at_last > 5:
       ratio = analogue_at_target / analogue_at_last
       weight = 0.7 if 0.5 <= ratio <= 2.0 else 0.3
       prediction = last_obs * (1 + weight * (ratio - 1))
     The adaptive weight captures more seasonal signal when the ratio is moderate
     (0.5-2.0, indicating a reliable year-over-year pattern) and damps more
     aggressively when the ratio is extreme (protecting against noise).
  4. If analogue_at_last <= 5:
       prediction = analogue_at_target (fallback for small denominator)

- For target_lag_days > 30 (long lag): unchanged from parent
  (peak-to-peak calibrated analogue).

- Clamp to max(0, prediction); if not finite, set to 0.0.

Rationale:
The parent's fixed 50% blend (MAE 262.48) improved over the full ratio (283.61)
but applies uniform damping regardless of ratio reliability. On short-lag origins
where the ratio is moderate (0.5-2.0), the seasonal pattern is trustworthy and a
higher weight (0.7) should be used. When the ratio is extreme, a lower weight
(0.3) protects against noise. This should reduce MAE on the 28 short-lag origins
where the fixed 50% blend under-corrects for moderate ratios.

Check trace (n036-d000):
  target_end_date=2024-11-23, last_date=2024-11-09, lag=14 days <= 30
  last_obs = 34
  analogue_at_target: closest to 2023-11-23 -> 2023-11-25 -> 102
  analogue_at_last: closest to 2023-11-09 -> 2023-11-11 -> 54
  ratio = 102/54 = 1.8889
  0.5 <= 1.8889 <= 2.0, so weight = 0.7
  prediction = 34 * (1 + 0.7*(1.8889-1)) = 34 * 1.6222 = 55.16
  This lies strictly between parent's 49.11 (weight 0.5) and full-ratio 64.2 (weight 1.0).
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
        # Short lag: ratio-magnitude-adaptive damping
        analogue_target_date = target_end_date - pd.Timedelta(days=365)
        analogue_last_date = last_date - pd.Timedelta(days=365)

        analogue_at_target = find_analogue(analogue_target_date)
        analogue_at_last = find_analogue(analogue_last_date)

        if analogue_at_last > 5:
            ratio = analogue_at_target / analogue_at_last
            if 0.5 <= ratio <= 2.0:
                weight = 0.7
            else:
                weight = 0.3
            prediction = last_obs * (1.0 + weight * (ratio - 1.0))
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