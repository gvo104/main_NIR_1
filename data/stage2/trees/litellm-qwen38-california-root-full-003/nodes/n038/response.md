

```python
"""
Lag-adaptive forecasting for weekly California influenza hospital admissions.

Mechanism:
- Compute target_lag_days = (target_end_date - last_observed_date).days
- If target_lag_days <= 28: forecast = y[-1] (the last observation, i.e. persistence).
  Rationale: flu admissions exhibit trending behavior (rising/falling season)
  where the most recent observation best captures the current direction.
  Averaging dilutes this signal and worsens MAE (n008 scored 516.03 vs n018's 781.01).
- If target_lag_days > 28: forecast = admissions from the row whose date is
  closest to target_end_date - 364 days (seasonal naive / same-week-last-year).
  Rationale: for long-lag origins the last observation is stale; the annual
  cycle provides the strongest available signal without trend extrapolation.
- Fallback for long-lag case: if the closest row is more than 14 days from
  target_minus_52w (seasonal gap), use the mean of observations from the same
  calendar month in the prior year; if that set is empty, use the overall mean.
- Forecast is clipped to nonnegative and checked for finiteness.

Applicability: Designed for the observed validation regime where 28 origins
have ~14-day lag (persistence captures the current trend level) and 7
origins have 161-203 day lag (seasonal naive captures the annual cycle).

Deviation from parent: Replaces the 4-week mean with last-observation
persistence for the short-lag branch, based on empirical evidence that
trending behavior makes the most recent value a better 14-day-ahead predictor.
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

    dates = pd.DatetimeIndex(df["date"].values)
    y = df["admissions"].values.astype(float)
    n = len(df)

    last_observed_date = dates[-1]
    target_lag_days = (target_end_date - last_observed_date).days

    if target_lag_days <= 28:
        # Short lag: persistence (last observation)
        prediction = float(y[-1])
    else:
        # Long lag: seasonal naive (same week last year)
        target_minus_52w = target_end_date - pd.Timedelta(days=364)
        date_diffs = np.abs((dates - target_minus_52w).days).values
        idx = int(np.argmin(date_diffs))

        if date_diffs[idx] <= 14:
            prediction = float(y[idx])
        else:
            # Fallback: mean of same calendar month in the prior year
            target_month = target_end_date.month
            target_year = target_end_date.year
            mask = (df["date"].dt.month == target_month) & (
                df["date"].dt.year == target_year - 1
            )
            if mask.any():
                prediction = float(y[mask.values].mean())
            else:
                prediction = float(np.mean(y))

    # Clip to nonnegative
    prediction = max(0.0, prediction)

    # Safety: ensure finite
    if not np.isfinite(prediction):
        prediction = float(np.mean(y))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```