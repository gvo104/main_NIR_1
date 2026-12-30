

```python
"""
Bounded Seasonal Ratio: Multi-Year Seasonal Average for Long Lag + Damped Seasonal Ratio (capped) for Short Lag.

Mechanism:
- For target_lag_days <= 30 (short lag):
  - Damped seasonal ratio with 0.5 damping factor.
  - Find analogue_at_target (closest to target_end_date - 365)
  - Find analogue_at_last (closest to last_date - 365)
  - If analogue_at_last > 5:
      ratio = analogue_at_target / analogue_at_last
      ratio = min(ratio, 3.0)   # Bounded ratio to prevent extreme extrapolation from low-base denominators
      prediction = last_obs * (1.0 + 0.5 * (ratio - 1.0))
  - Else: prediction = last_obs (persistence fallback)

- For target_lag_days > 30 (long lag):
  - For offset in [1, 2, 3]: compute analogue_date = target_end_date - offset*365 days
  - Find the observation closest to analogue_date; if within 14 days, record its value
  - If at least one value found: prediction = mean of found values
  - If none found: prediction = last_obs (persistence fallback)

- Clamp to max(0, prediction); if not finite, set 0.

Deviation from parent: Added ratio = min(ratio, 3.0) cap in the short-lag branch.
This prevents over-prediction when the base analogue value is very small (early or late
season when admissions are near zero), reducing MAE on origins where the uncapped ratio
would be inflated by a noisy low denominator.

Check trace (target_end_date=2024-11-23, last_date=2024-11-09, last_obs=34, lag=14):
  Short lag branch (14 <= 30):
  analogue_target_date = 2024-11-23 - 365 = 2023-11-23
  analogue_last_date = 2024-11-09 - 365 = 2023-11-09
  analogue_at_target = 102 (2023-11-25, 2 days away)
  analogue_at_last = 54 (2023-11-11, 2 days away)
  ratio = 102/54 ≈ 1.889 < 3.0, cap not triggered
  prediction = 34 * (1.0 + 0.5 * (1.889 - 1.0)) = 34 * 1.444 ≈ 49.1
"""

import json
import os

import numpy as np
import pandas as pd

MAX_ANALOGUE_DISTANCE_DAYS = 14
RATIO_CAP = 3.0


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

    def find_analogue(target_date, max_distance_days=None):
        """Return the admission value of the observation closest to target_date.
        If max_distance_days is specified, return None if closest is farther than that.
        Returns None if df is empty."""
        if len(df) == 0:
            return None
        date_diffs = (df["date"] - target_date).abs()
        idx = date_diffs.idxmin()
        min_distance = date_diffs.loc[idx]
        if max_distance_days is not None and min_distance > pd.Timedelta(
            days=max_distance_days
        ):
            return None
        return float(df["admissions"].iloc[idx])

    if target_lag_days <= 30:
        # Short lag: damped seasonal ratio with bounded ratio
        analogue_target_date = target_end_date - pd.Timedelta(days=365)
        analogue_last_date = last_date - pd.Timedelta(days=365)

        analogue_at_target = find_analogue(analogue_target_date)
        analogue_at_last = find_analogue(analogue_last_date)

        if analogue_at_target is None or analogue_at_last is None:
            prediction = last_obs
        elif analogue_at_last > 5:
            ratio = analogue_at_target / analogue_at_last
            ratio = min(ratio, RATIO_CAP)
            prediction = last_obs * (1.0 + 0.5 * (ratio - 1.0))
        else:
            prediction = last_obs
    else:
        # Long lag (> 30 days): multi-year seasonal average
        values = []
        for offset in [1, 2, 3]:
            analogue_date = target_end_date - pd.Timedelta(days=offset * 365)
            val = find_analogue(
                analogue_date, max_distance_days=MAX_ANALOGUE_DISTANCE_DAYS
            )
            if val is not None:
                values.append(val)

        if values:
            prediction = float(np.mean(values))
        else:
            prediction = last_obs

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