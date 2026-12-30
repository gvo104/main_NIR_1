

```python
"""
Holt-Winters Additive Seasonal (period=52) for weekly Illinois influenza hospital admissions.

Mechanism: Fits an additive Holt-Winters model with 52-week seasonality to capture
both the annual seasonal shape and year-over-year level changes. For short-lag origins,
the model captures recent momentum via the level and trend components; for long-lag
origins, the seasonal component dominates, effectively reproducing the annual analogue
with a level adjustment from the fitted trend.

Fallback: If the model raises an exception or produces a non-finite/negative forecast,
falls back to the annual analogue (closest observation to target_end_date - 365 days).
If fewer than 52 observations are available, uses the annual analogue directly.

Deviations from plan: None material. The plan's steps computation and forecast
extraction are implemented as specified.
"""

import json
import os
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def load_history(path):
    """Load history.csv and return a float Series indexed by date, sorted."""
    df = pd.read_csv(path)
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').reset_index(drop=True)
    series = df.set_index('date')['admissions'].astype(float)
    return series


def annual_analogue(series, target_end_date):
    """Return the observation closest in date to (target_end_date - 365 days)."""
    target_analogue = target_end_date - pd.Timedelta(days=365)
    # Use get_indexer with 'nearest' to find the closest date
    idx = series.index.get_indexer([target_analogue], method='nearest')[0]
    if idx >= 0:
        return float(series.iloc[idx])
    # Fallback if index is empty (shouldn't happen)
    return 0.0


def main():
    # Load task configuration
    with open('./input/task.json', 'r') as f:
        task = json.load(f)

    target_end_date = pd.to_datetime(task['target_end_date'])

    # Load history
    series = load_history('./input/history.csv')

    last_obs_date = series.index[-1]

    # Compute forecast horizon in weeks
    steps = round((target_end_date - last_obs_date).days / 7)

    if steps < 1:
        # Target is at or before last observation; use last value
        prediction = max(0.0, float(series.iloc[-1]))
    elif len(series) < 52:
        # Insufficient data for a full seasonal cycle; use annual analogue
        prediction = annual_analogue(series, target_end_date)
    else:
        # Main mechanism: Holt-Winters additive seasonal
        try:
            model = ExponentialSmoothing(
                series,
                trend='add',
                seasonal='add',
                seasonal_periods=52,
                initialization_method='estimated'
            ).fit(optimized=True)

            # Get forecast for `steps` periods ahead
            fc = model.get_forecast(steps).predicted_mean
            prediction = float(fc.iloc[-1])

            if not np.isfinite(prediction) or prediction < 0:
                prediction = annual_analogue(series, target_end_date)
        except Exception:
            # Fallback to annual analogue on any model failure
            prediction = annual_analogue(series, target_end_date)

    # Ensure nonnegative and finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs('./working', exist_ok=True)
    with open('./working/prediction.json', 'w') as f:
        json.dump({"prediction": prediction}, f)


if __name__ == '__main__':
    main()
```