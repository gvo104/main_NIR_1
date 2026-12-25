

```python
"""
Seasonal differencing blend for short-lag origins.

Mechanism:
- Read task.json and history.csv.
- Compute target_lag_days = (target_end_date - last_observed_date).days
- Compute target_lag_weeks = max(1, round(target_lag_days / 7))
- Compute seasonal_naive (SN): observation closest to (target_end_date - 364 days), valid if within 21 days.
- Compute LY_recent: observation closest to (last_date - 364 days), valid if within 21 days.
- Fit Holt-Winters (additive damped trend, additive 52-week seasonal, estimated init) if n >= 104.
- Decision logic:
  - If target_lag_days <= 14 AND HW available:
    - If both SN and LY_recent are valid:
      seasonal_diff = y[-1] + (SN - LY_recent)
      prediction = 0.5 * HW_forecast + 0.5 * seasonal_diff
    - If LY_recent is unavailable (fall back to parent logic):
      Compute CV of last 4 values. If CV > 0.25: prediction = HW
      Else if SN available: prediction = 0.6*HW + 0.4*SN
      Else: prediction = HW
  - If target_lag_days > 14 OR n < 104:
    prediction = seasonal_naive if available, else mean(y)
- Clip to max(0, prediction); ensure finite with fallback mean(y).

Rationale:
In the short-lag case, the seasonal-differencing component captures last year's week-over-week
seasonal acceleration directly on the most recent level. This is fundamentally different from
HW's parametric exponential smoothing, which may have smoothing lag during rapid onset or decline.
Blending 50/50 with HW provides a robust forecast that leverages both the parametric model
and the direct seasonal signal.

Deviation from parent: The parent used a CV-gated blend of HW and seasonal_naive. This version
replaces that with a seasonal-differencing blend when both SN and LY_recent are available,
capturing the year-over-year seasonal change applied to the current level.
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

    # Compute seasonal naive anchor (SN): closest to target_end_date - 364d
    seasonal_naive = None
    target_minus_52w = target_end_date - pd.Timedelta(days=364)
    date_diffs_sn = np.abs((dates - target_minus_52w).days).values
    idx_sn = int(np.argmin(date_diffs_sn))
    if date_diffs_sn[idx_sn] <= 21:
        seasonal_naive = float(y[idx_sn])

    # Compute LY_recent: closest to last_date - 364d
    ly_recent = None
    last_minus_52w = last_date - pd.Timedelta(days=364)
    date_diffs_ly = np.abs((dates - last_minus_52w).days).values
    idx_ly = int(np.argmin(date_diffs_ly))
    if date_diffs_ly[idx_ly] <= 21:
        ly_recent = float(y[idx_ly])

    # Try Holt-Winters if we have enough data (at least 2 full seasons)
    hw_forecast = None
    if n >= 104:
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

    # Compute trend strength: CV of last 4 values (for fallback)
    if n >= 4:
        last4 = y[-4:]
        cv = float(np.std(last4)) / max(float(np.mean(last4)), 1.0)
    else:
        cv = 1.0

    # Decision logic
    if target_lag_days <= 14 and hw_forecast is not None and np.isfinite(hw_forecast):
        if seasonal_naive is not None and ly_recent is not None:
            # Seasonal differencing blend
            seasonal_diff = float(y[-1]) + (seasonal_naive - ly_recent)
            prediction = 0.5 * hw_forecast + 0.5 * seasonal_diff
        else:
            # Fallback to parent logic: CV gate
            if cv > 0.25:
                prediction = hw_forecast
            elif seasonal_naive is not None:
                prediction = 0.6 * hw_forecast + 0.4 * seasonal_naive
            else:
                prediction = hw_forecast
    else:
        # Long lag or insufficient data for HW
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