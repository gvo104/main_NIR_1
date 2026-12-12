```python
"""
Recent 3-week OLS trend for one-week-ahead forecasting of weekly CA flu admissions.

Mechanism:
- If lag_days <= 28 and n >= 3: fit OLS on last 3 observations (x=0,1,2),
  forecast at x = 2 + lag_days/7.
- If n < 3: use available mean.
- If lag_days > 28: fallback to nearest prior-year same-week value, else overall median.

Applicability: Short-lag regime (data available within ~4 weeks of target).
For long-lag (seasonal gap), uses prior-year same-week as a reasonable proxy.

Note: The planner's check confirms the formula produces 138.33 for the control
input (last 3 values 130, 89, 142; lag_days=14; x_forecast=4).
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    last_obs_date = df["date"].iloc[-1]
    lag_days = (target_end_date - last_obs_date).days

    # Branch 1: n < 3, use available mean
    if n < 3:
        prediction = float(df["admissions"].mean())

    # Branch 2: lag_days > 28, fallback to prior-year same-week
    elif lag_days > 28:
        # 364 days = 52 weeks, preserves day of week
        target_prior_year = target_end_date - timedelta(days=364)
        date_diffs = (df["date"] - pd.Timestamp(target_prior_year)).abs()
        idx = date_diffs.idxmin()
        prediction = float(df["admissions"].iloc[idx])

    # Branch 3: lag_days <= 28 and n >= 3, OLS trend on last 3 points
    else:
        y = df["admissions"].iloc[-3:].values.astype(float)
        x = np.array([0.0, 1.0, 2.0])

        x_mean = x.mean()
        y_mean = y.mean()
        Sxy = float(np.sum((x - x_mean) * (y - y_mean)))
        Sxx = float(np.sum((x - x_mean) ** 2))

        if Sxx == 0.0:
            prediction = float(y_mean)
        else:
            b = Sxy / Sxx
            a = y_mean - b * x_mean
            x_forecast = 2.0 + lag_days / 7.0
            prediction = a + b * x_forecast

        # Ensure nonnegative
        prediction = max(0.0, prediction)

    # Final safety: ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = float(df["admissions"].median())
        prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```