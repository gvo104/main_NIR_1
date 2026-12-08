```python
"""
Seasonal exponential smoothing (Holt-Winters additive, period 52) for short-lag origins,
with fallback to the parent's seasonal-dominant blend for long-lag origins.

Mechanism:
  1. Read history.csv and task.json. Parse target_end_date.
  2. If history is empty, write prediction 0.
  3. Compute lag_days = (target_end_date - last_date).days, clamped >= 0.
  4. If lag_days > 28: use the parent's seasonal-dominant blend logic.
  5. If lag_days <= 28 (short-lag path):
     a. Compute steps = round(lag_days / 7).
     b. If n >= 104 and steps >= 1:
        - Fit Holt-Winters (additive trend, additive seasonal, period=52, init=estimated)
        - Forecast `steps` periods ahead
        - model_pred = last forecast value
     c. Fallback: if model raises exception, history < 104 rows, or model_pred
        non-finite/negative, set model_pred = last_val.
     d. Compute y52 (nearest obs within 14 days of target_end_date - 364d; fallback last_val).
     e. pred = 0.6 * model_pred + 0.4 * y52.
  6. Clamp pred to non-negative finite.
  7. Write to ./working/prediction.json.

Rationale:
  For short-lag origins (gap <= 28 days), the last observation is from the same flu season
  as the target. A full seasonal decomposition captures the intra-seasonal position and
  recent level shift better than a two-point blend. For long-lag origins (> 28 days),
  multi-step forecasting becomes unreliable, so we fall back to the parent's blend.

Control trace (target_end_date=2024-11-16, last_date=2024-04-27, last_val=2337,
y52=3422 at 2023-11-18): lag_days=203 > 28, triggers parent fallback.
base_weight=14/217≈0.0645, weight=max(0.0645,0.5)=0.5, pred=0.5*2337+0.5*3422=2879.5. ✓
"""

import json
import os
import math
import numpy as np
import pandas as pd


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    if n == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    dates = pd.DatetimeIndex(df["date"].values)
    values = df["admissions"].values.astype(float)

    last_date = dates[-1]
    last_val = values[-1]

    # Compute lag_days
    lag_days = (target_end_date - last_date).days
    if not math.isfinite(lag_days) or lag_days < 0:
        lag_days = task.get("target_lag_days", 14)
    lag_days = max(0, int(lag_days))

    # Compute y52: nearest observation within 14 days of target_end_date - 364d
    target_52w = target_end_date - pd.Timedelta(days=364)
    idx = dates.get_indexer([target_52w], method="nearest")[0]
    if idx is not None and 0 <= idx < n:
        ref_date = dates[idx]
        diff_days = abs((ref_date - target_52w).days)
        if diff_days <= 14:
            y52 = values[idx]
        else:
            y52 = last_val
    else:
        y52 = last_val

    if lag_days > 28:
        # Long-lag path: parent's seasonal-dominant blend
        base_weight = 14.0 / (14.0 + lag_days)
        if lag_days > 60 and abs(y52 - last_val) > 1e-9:
            weight = max(base_weight, 0.5)
        else:
            weight = base_weight
        pred = (1.0 - weight) * last_val + weight * y52
    else:
        # Short-lag path: Holt-Winters seasonal exponential smoothing
        steps = round(lag_days / 7)

        model_pred = None
        if n >= 104 and steps >= 1:
            try:
                from statsmodels.tsa.holtwinters import ExponentialSmoothing
                model = ExponentialSmoothing(
                    values,
                    trend='add',
                    seasonal='add',
                    seasonal_periods=52,
                    initialization_method='estimated'
                )
                fitted = model.fit()
                forecast = fitted.forecast(steps)
                model_pred = float(forecast[-1])
                if not math.isfinite(model_pred) or model_pred < 0:
                    model_pred = None
            except Exception:
                model_pred = None
        elif n >= 104 and steps == 0:
            # Target is same week as last observation; use last value
            model_pred = last_val

        if model_pred is None:
            model_pred = last_val

        pred = 0.6 * model_pred + 0.4 * y52

    # Clamp to non-negative finite
    if not math.isfinite(pred) or pred < 0:
        pred = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(pred)}, f)


if __name__ == "__main__":
    main()
```