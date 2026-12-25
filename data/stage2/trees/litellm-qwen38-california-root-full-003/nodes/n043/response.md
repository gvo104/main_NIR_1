

```python
"""
Trend-gated blend: Holt-Winters with seasonal naive anchor, gated on recent trend strength.

Mechanism:
- Read task.json and history.csv.
- Compute target_lag_days = (target_end_date - last_observed_date).days
- Compute target_lag_weeks = max(1, round(target_lag_days / 7))
- Compute seasonal_naive: observation closest to (target_end_date - 364 days), if within 21 days.
- If n >= 104: fit ExponentialSmoothing (additive damped trend, additive 52-week seasonal, estimated init).
- Compute trend_strength: CV of last 4 values (std / max(mean, 1)). If n < 4, CV = 1.0.
- Decision logic:
  - If target_lag_days <= 14 AND HW available:
    - If CV > 0.25 (strong trend): prediction = HW forecast (no blend)
    - Else (flat): if seasonal_naive available, prediction = 0.6*HW + 0.4*seasonal_naive; else HW
  - If target_lag_days > 14 OR n < 104: prediction = seasonal_naive if available, else mean(y)
- Clip to max(0, prediction); ensure finite with fallback mean(y).

Rationale:
During rapid seasonal onset or decline (high CV of recent values), the damped-trend HW model
is more responsive and the seasonal naive from last year may be misleading (e.g., last year's
peak was at a different magnitude). In stable/flat periods (low CV), the seasonal naive provides
a useful anchor from the same season last year, and blending helps.

Deviation from parent: The parent always blended 0.6*HW + 0.4*seasonal_naive when both were
available. This version gates the blend on recent trend strength, using pure HW when the recent
trend is strong (CV > 0.25) to avoid pulling the forecast toward a potentially uninformative
seasonal anchor during rapid changes.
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

    # Compute seasonal naive anchor
    seasonal_naive = None
    target_minus_52w = target_end_date - pd.Timedelta(days=364)
    date_diffs = np.abs((dates - target_minus_52w).days).values
    idx_sn = int(np.argmin(date_diffs))
    if date_diffs[idx_sn] <= 21:
        seasonal_naive = float(y[idx_sn])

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

    # Compute trend strength: CV of last 4 values
    if n >= 4:
        last4 = y[-4:]
        cv = float(np.std(last4)) / max(float(np.mean(last4)), 1.0)
    else:
        cv = 1.0

    # Decision logic
    if target_lag_days <= 14 and hw_forecast is not None and np.isfinite(hw_forecast):
        if cv > 0.25:
            # Strong trend: use pure HW
            prediction = hw_forecast
        else:
            # Flat: blend with seasonal naive if available
            if seasonal_naive is not None:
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