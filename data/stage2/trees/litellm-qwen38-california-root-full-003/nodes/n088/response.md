

```python
"""
Pooled seasonal anchor for long-lag origins.

Mechanism:
- Read task.json and history.csv.
- Compute target_lag_days = (target_end_date - last_observed_date).days
- If target_lag_days > 14 or n < 104 (long-lag / insufficient-data branch):
  1. Compute anchor_date = target_end_date - 364 days
  2. Find all rows where |date - anchor_date| <= 21 days
  3. If at least one such row exists, prediction = median of their admissions values
  4. If none exist, fall back to mean(y)
  5. Clip to max(0, prediction); ensure finite
- If target_lag_days <= 14 and n >= 104 (short-lag branch):
  - Fit ExponentialSmoothing (additive damped trend, additive 52-week seasonal)
  - Compute trend strength: CV of last 4 values
  - If CV > 0.25: prediction = HW forecast
  - Else: blend 0.6*HW + 0.4*seasonal_naive (if available), else HW
- Clip to nonnegative; ensure finite.

Rationale:
The long-lag case (e.g., 83 rows spanning Oct 2022 to Apr 2024) includes multiple weeks
from the same season last year. Instead of selecting only the single closest observation
to the seasonal anchor, pooling all observations within ±21 days of the anchor and taking
the median provides a more robust seasonal level estimate, reducing forecast variance
compared to the parent's single-point seasonal naive.

Deviation from parent: The parent used a single-point seasonal naive (closest observation
to target_end_date - 364 days) in the long-lag branch. This version pools all observations
within ±21 days of that anchor and takes the median, which is more stable when multiple
weeks from the same season are available.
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

    last_date = dates[-1]
    target_lag_days = (target_end_date - last_date).days
    target_lag_weeks = max(1, round(target_lag_days / 7))

    if target_lag_days > 14 or n < 104:
        # Long-lag or insufficient-data branch: pooled seasonal anchor
        anchor_date = target_end_date - pd.Timedelta(days=364)
        date_diffs = np.abs((dates - anchor_date).days).values
        mask = date_diffs <= 21
        if np.any(mask):
            prediction = float(np.median(y[mask]))
        else:
            prediction = float(np.mean(y))
    else:
        # Short-lag branch: HW with trend-gated blend
        # Compute seasonal naive anchor for blending
        seasonal_naive = None
        target_minus_52w = target_end_date - pd.Timedelta(days=364)
        date_diffs = np.abs((dates - target_minus_52w).days).values
        idx_sn = int(np.argmin(date_diffs))
        if date_diffs[idx_sn] <= 21:
            seasonal_naive = float(y[idx_sn])

        # Try Holt-Winters
        hw_forecast = None
        try:
            from statsmodels.tsa.holtwinters import ExponentialSmoothing

            model = ExponentialSmoothing(
                y,
                trend="add",
                damped_trend=True,
                seasonal="add",
                seasonal_periods=52,
                initialization_method="estimated",
            )
            fitted = model.fit()
            forecast = fitted.forecast(target_lag_weeks)
            hw_forecast = float(forecast[-1])
        except Exception:
            hw_forecast = None

        # Compute trend strength: CV of last 4 values
        if n >= 4:
            last4 = y[-4:]
            cv = float(np.std(last4)) / max(float(np.mean(last4)), 1.0)
        else:
            cv = 1.0

        if hw_forecast is not None and np.isfinite(hw_forecast):
            if cv > 0.25:
                prediction = hw_forecast
            else:
                if seasonal_naive is not None:
                    prediction = 0.6 * hw_forecast + 0.4 * seasonal_naive
                else:
                    prediction = hw_forecast
        else:
            # HW failed, fall back to seasonal naive or mean
            if seasonal_naive is not None:
                prediction = seasonal_naive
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