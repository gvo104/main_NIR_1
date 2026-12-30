

```python
"""
Damped Seasonal Ratio for All Lags.

Mechanism:
- For all target_lag_days (both short <= 30 and long > 30):
  - Find analogue_at_target: closest observation to (target_end_date - 365 days)
  - Find analogue_at_last: closest observation to (last_date - 365 days)
  - If both found and analogue_at_last > 5:
    ratio = analogue_at_target / analogue_at_last
    prediction = last_obs * (1.0 + 0.5 * (ratio - 1.0))
  - Else: prediction = last_obs (persistence fallback)

- Clamp to max(0, prediction); if not finite, set 0.

This replaces the parent's multi-year seasonal average for long lags with the
same damped ratio formula used for short lags. The damped ratio incorporates
the current season's level (last_obs), making it responsive to whether the
current season is stronger or weaker than past years. Ancestor n016 (damped
ratio for all lags, MAE 264.84) outperformed n035 (multi-year average for
long lag, MAE 275.80) by 11 points, directly implicating the multi-year
average as the source of regression on the 7 long-lag origins.

No distance cap is needed for the long-lag branch because history always spans
at least ~1.6 years (minimum 83 weekly rows), ensuring the 365-day analogue
dates fall within the available history.

Check trace (target_end_date=2024-11-16, last_date=2024-04-27, last_obs=86, lag=203):
  Long lag branch (203 > 30):
  analogue_target_date = 2024-11-16 - 365 = 2023-11-16
  Closest observation: 2023-11-18 (2 days) -> 72
  analogue_last_date = 2024-04-27 - 365 = 2023-04-27
  Closest observation: 2023-04-29 (2 days) -> 19
  analogue_at_last = 19 > 5:
  ratio = 72/19 ≈ 3.789
  prediction = 86 * (1.0 + 0.5 * (3.789 - 1.0)) = 86 * 2.395 ≈ 206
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
        """Return the admission value of the observation closest to target_date.
        Returns None if df is empty."""
        if len(df) == 0:
            return None
        date_diffs = (df["date"] - target_date).abs()
        idx = date_diffs.idxmin()
        return float(df["admissions"].iloc[idx])

    # Damped seasonal ratio (same formula for all lags)
    analogue_target_date = target_end_date - pd.Timedelta(days=365)
    analogue_last_date = last_date - pd.Timedelta(days=365)

    analogue_at_target = find_analogue(analogue_target_date)
    analogue_at_last = find_analogue(analogue_last_date)

    if analogue_at_target is None or analogue_at_last is None:
        prediction = last_obs
    elif analogue_at_last > 5:
        ratio = analogue_at_target / analogue_at_last
        prediction = last_obs * (1.0 + 0.5 * (ratio - 1.0))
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