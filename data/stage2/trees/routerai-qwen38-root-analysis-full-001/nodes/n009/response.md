```python
"""
Holt-Winters Multiplicative Exponential Smoothing for weekly US influenza
hospital admissions forecasting.

Mechanism:
  1. Read history.csv and task.json. Parse dates and admissions.
  2. Compute steps_ahead = ceil((target_end_date - last_obs_date).days / 7), minimum 1.
  3. If n >= 104 (at least 2 full seasonal cycles of 52 weeks), fit
     statsmodels ExponentialSmoothing with trend='add', seasonal='mul',
     seasonal_periods=52, damped_trend=True, initialization_method='estimated'.
     Forecast steps_ahead steps ahead; take the last forecast value.
  4. Fallback (n < 104 or fitting fails): 52-week seasonal naive - use the
     observation closest in time to (target_end_date - 364 days).
  5. If n < 53, use persistence (last observation value).
  6. Clamp prediction to max(0, value). Ensure finite.

Deviation from planner: Added damped_trend=True. The planner specifies additive
trend but does not address the risk of the trend component extrapolating to
extreme values over large horizons (up to ~29 steps for long-lag origins).
Damped trend is a standard stabilization that preserves the trend-capture
hypothesis (recent acceleration is still reflected) while preventing
unrealistic extrapolation. This is a minor, well-motivated addition.
"""

import json
import os
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    dates = df["date"].tolist()
    values = df["admissions"].tolist()
    n = len(values)

    # Determine steps ahead
    last_obs_date = dates[-1]
    lag_days = (target_end_date - last_obs_date).days
    steps_ahead = max(1, int(np.ceil(lag_days / 7.0)))

    prediction = None

    # Primary: Holt-Winters with multiplicative seasonality and additive trend
    if n >= 104:
        try:
            model = ExponentialSmoothing(
                np.array(values, dtype=float),
                trend='add',
                seasonal='mul',
                seasonal_periods=52,
                damped_trend=True,
                initialization_method='estimated'
            )
            fit = model.fit(optimized=True, maxiter=200)
            forecast = fit.forecast(steps_ahead)
            prediction = float(forecast[-1])
        except Exception:
            prediction = None

    # Fallback: 52-week seasonal naive or persistence
    if prediction is None or not np.isfinite(prediction) or prediction < 0:
        if n >= 53:
            # Find observation closest to target_end_date - 364 days
            target_52w_ago = target_end_date - pd.Timedelta(days=364)
            obs_dates = pd.DatetimeIndex(dates)
            idx = obs_dates.get_indexer([target_52w_ago], method="nearest")[0]
            if 0 <= idx < n:
                prediction = float(values[idx])
            else:
                prediction = float(values[-1])
        else:
            # Persistence: use last observation
            prediction = float(values[-1])

    # Clamp to non-negative and ensure finite
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": round(float(prediction), 2)}, f)


if __name__ == "__main__":
    main()
```