```python
#!/usr/bin/env python3
"""
Trend-extrapolated short-lag forecast for weekly US influenza hospital admissions.

Mechanism:
- Short-lag regime (target_lag_days <= 14): Fit a linear regression on the last
  4 observations (or all if fewer, minimum 3) using week index (0,1,2,3) as the
  predictor. Extrapolate to the target week index = (n_use - 1) + target_lag_days/7.
  If the absolute slope is less than 50 admissions/week (weak trend), fall back
  to persistence (last value). If the predicted value is negative, clip to 0.
  Rationale: During seasonal transitions (ramp-up or decline), pure persistence
  is biased because it ignores the recent slope. Linear extrapolation captures
  momentum and should reduce MAE on short-lag origins with consistent trends.

- Long-lag regime (target_lag_days > 14): Use annual analogue (value closest
  to target_end_date - 364 days). If history has fewer than 55 rows, use the
  median of all observations.

Fallbacks:
- 0 rows: predict 0.0
- 1 row: predict that value
- Fewer than 3 rows in short-lag: use persistence

Expected MAE improvement over parent: concentrated on the short-lag origins
where the trend is strong (slope >= 50/week), particularly during seasonal
ramp-up or decline phases.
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
            # Short-lag: trend extrapolation
            if n_rows < 3:
                # Not enough data for a meaningful slope
                prediction = float(df["admissions"].iloc[-1])
            else:
                # Take last 4 observations (or all if fewer)
                n_use = min(4, n_rows)
                recent = df.tail(n_use)
                y = recent["admissions"].values.astype(float)
                x = np.arange(n_use, dtype=float)

                # Fit linear regression: y = slope * x + intercept
                slope, intercept = np.polyfit(x, y, 1)

                if abs(slope) < 50:
                    # Weak trend: fall back to persistence
                    prediction = float(df["admissions"].iloc[-1])
                else:
                    # Extrapolate to target week index
                    target_index = (n_use - 1) + target_lag_days / 7.0
                    prediction = intercept + slope * target_index
                    # Clip to nonnegative
                    prediction = max(0.0, prediction)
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