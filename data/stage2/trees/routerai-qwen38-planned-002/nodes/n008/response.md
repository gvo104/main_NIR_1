

```python
"""ETS state-space model with multiplicative 52-week seasonality for influenza
hospital admission forecasting. Uses statsmodels ETS to jointly estimate level
and seasonal components via Kalman filtering, providing more stable seasonal
forecasts than per-week medians. Handles variable gaps to target_end_date via
forecast horizon. Falls back to persistence on convergence failure or short
history. Deviation: uses maxiter=500 for improved convergence on short series."""

import json
from pathlib import Path
import pandas as pd
import numpy as np
from statsmodels.tsa.statespace.exponential_smoothing import ETS


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    dates = pd.DatetimeIndex(history["date"].values)
    values = history["admissions"].values.astype(float)

    if len(values) == 0:
        return 0.0

    # Ensure positive values for multiplicative seasonality
    offset = 0.0
    if np.min(values) <= 0:
        offset = 1.0
        values = values + offset

    last_val = float(values[-1])

    # Fallback for very short history
    if len(values) < 60:
        return max(0.0, float(last_val - offset))

    try:
        model = ETS(
            values,
            trend='none',
            damped_trend=False,
            seasonal='multiplicative',
            seasonal_periods=52,
            initialization_level='cf',
            initialization_seasonal='heuristic',
            error='additive',
            damped_seasonal=False,
        ).fit(disp=False, maxiter=500)

        last_date = dates[-1]
        gap_weeks = int(round((target_end - last_date).days / 7))

        if gap_weeks <= 0:
            forecast_value = float(model.fittedvalues[-1])
        else:
            fc = model.forecast(gap_weeks)
            forecast_value = float(np.asarray(fc).flatten()[-1])

        prediction = max(0.0, forecast_value - offset)
        return prediction
    except Exception:
        return max(0.0, float(last_val - offset))


history = pd.read_csv("input/history.csv", parse_dates=["date"])
task = json.loads(Path("input/task.json").read_text())
prediction = float(forecast(history, task))
Path("working").mkdir(exist_ok=True)
Path("working/prediction.json").write_text(
    json.dumps({"prediction": prediction}, allow_nan=False)
)
```