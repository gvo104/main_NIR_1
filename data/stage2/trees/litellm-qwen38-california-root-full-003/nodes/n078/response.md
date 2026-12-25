

```python
"""
Short-lag additive seasonal ETS for weekly California influenza hospital admissions.

Mechanism:
- Parse task.json and history.csv; filter date <= issue_date; sort by date.
- Compute target_lag_days = (target_end_date - last_observed_date).days
- If target_lag_days <= 28 (short-lag branch):
  - Let h = max(1, ceil((target_end_date - last_date).days / 7))
  - If n >= 53: fit statsmodels.tsa.holtwinters.ExponentialSmoothing with
    trend='add', seasonal='add', seasonal_periods=52, initialization_method='estimated'
  - Take the last value of model.fit().forecast(h), clip to >= 0
  - If fitting raises or result is nonfinite, fallback to persistence y[-1]
  - If n < 53, use persistence y[-1]
- If target_lag_days > 28 (long-lag branch, unchanged from parent):
  - Seasonal naive: find the row closest to target_end_date - 364 days
  - If closest row is within 14 days, use its value
  - Otherwise, mean of same calendar month in prior year, or overall mean

Applicability: Designed for the validation regime where 28 origins have ~14-day lag
(ETS captures seasonal+trend structure) and 7 origins have 161-203 day lag
(seasonal naive captures the annual cycle).

Deviation from parent: Replaces the persistence (last observation) short-lag branch
with an additive Holt-Winters ETS model that leverages 52-week seasonality and trend.
The parent's persistence approach discards usable seasonal and trend information
when the final week is noisy inside a trending seasonal rise.
"""

import json
import os
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = pd.Timestamp(task["issue_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])

    # Filter: only use observations published by issue_date
    df = df[df["date"] <= issue_date].sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    dates = pd.DatetimeIndex(df["date"].values)
    y = df["admissions"].values.astype(float)
    n = len(df)

    last_observed_date = dates[-1]
    target_lag_days = (target_end_date - last_observed_date).days

    if target_lag_days <= 28:
        # Short lag: additive seasonal ETS
        h = max(1, int(np.ceil((target_end_date - last_observed_date).days / 7)))

        if n >= 53:
            try:
                model = ExponentialSmoothing(
                    y,
                    trend='add',
                    seasonal='add',
                    seasonal_periods=52,
                    initialization_method='estimated'
                )
                fitted = model.fit()
                fc = fitted.forecast(h)
                prediction = float(fc[-1])
                if not np.isfinite(prediction):
                    prediction = float(y[-1])
            except Exception:
                prediction = float(y[-1])
        else:
            prediction = float(y[-1])
    else:
        # Long lag: seasonal naive (same week last year) - unchanged from parent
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