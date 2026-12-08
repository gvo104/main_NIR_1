```python
#!/usr/bin/env python3
"""
Persistence short-lag forecast for weekly US influenza hospital admissions.

Mechanism:
- Short-lag regime (target_lag_days <= 14): Use pure persistence (last observed
  value). Rationale: linear extrapolation of the last 4 observations over 2 weeks
  amplifies week-to-week noise in flu admissions. Persistence is more stable
  because the 2-week gap is short relative to the seasonal timescale.

- Long-lag regime (target_lag_days > 14): Use annual analogue (value closest
  to target_end_date - 364 days). If history has fewer than 55 rows, use the
  median of all observations.

Fallbacks:
- 0 rows: predict 0.0
- 1 row: predict that value
- Clip to nonnegative.

This is a simplification of the parent (n010) which used trend extrapolation
for short-lag origins. The trend extrapolation produced MAE 6619.21, worse than
the regime-switch ancestor n004 which used pure persistence for short-lag and
achieved MAE 6235.57. The 384-point regression is concentrated on short-lag
origins (28 of 35), indicating the linear slope is a net negative signal at
the 2-week horizon.
"""

import json
import os

import numpy as np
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
            # Short-lag: pure persistence (last observed value)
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
    prediction = float(prediction)
    if not np.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```