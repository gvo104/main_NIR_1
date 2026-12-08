```python
#!/usr/bin/env python3
"""
Regime-switch forecasting for weekly US influenza hospital admissions.

Mechanism:
- Short-lag regime (target_lag_days <= 14): Use persistence (last observed value).
  Rationale: When the target is within 2 weeks of the last observation, the
  seasonal state has not shifted significantly, making the most recent value
  a stronger predictor than the annual analogue.
- Long-lag regime (target_lag_days > 14): Use annual analogue (value closest
  to target_end_date - 364 days). Rationale: When the target is far from the
  last observation, the recent value belongs to a different season, and the
  same-period-last-year value better captures the seasonal level.

Fallback: If history has fewer than 55 rows in the long-lag regime, use the
median of all observations. If history has 0 rows, predict 0.0. If 1 row,
use that value regardless of lag.

Expected MAE improvement over parent (pure annual analogue): concentrated on
the 28 short-lag origins where persistence should outperform a stale seasonal
reference.
"""

import json
import os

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
    elif n_rows == 1:
        prediction = float(df["admissions"].iloc[0])
    else:
        last_observed_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_observed_date).days

        if target_lag_days <= 14:
            # Short-lag: persistence
            prediction = float(df["admissions"].iloc[-1])
        else:
            # Long-lag: annual analogue
            if n_rows >= 55:
                target_minus_52 = target_end_date - pd.Timedelta(days=364)
                date_diffs = (df["date"] - target_minus_52).abs()
                idx = date_diffs.idxmin()
                prediction = float(df.loc[idx, "admissions"])
            else:
                prediction = float(df["admissions"].median())

    # Ensure finite and nonnegative
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```