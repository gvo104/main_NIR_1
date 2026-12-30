

```python
"""
Recent Linear Trend Extrapolation for weekly Illinois influenza hospital admissions.

Mechanism:
  - Take the last min(6, available) observations from history.csv.
  - Fit a linear trend y = a + b*x via OLS where x = 0,1,...,n-1.
  - Extrapolate to target_end_date using weeks_ahead = (target_end_date - last_obs_date).days / 7.0.
  - Forecast = a + b*(n-1 + weeks_ahead), clamped to >= 0.
  - Fallback to last observation if fewer than 3 points available.

Applicability:
  - Most reliable in short-lag (in-season, trending) regimes.
  - In long-lag (gap > 60 days), extrapolation from a declining spring trend
    typically yields a negative value clamped to 0, serving as a conservative lower bound.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    history = pd.read_csv('./input/history.csv', parse_dates=['date'])
    with open('./input/task.json', 'r') as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task['target_end_date'])

    # Ensure output directory exists
    os.makedirs('./working', exist_ok=True)

    # Get last min(6, available) observations
    n_avail = len(history)
    n_use = min(6, n_avail)
    recent = history.iloc[-n_use:].reset_index(drop=True)

    last_obs_date = recent['date'].iloc[-1]
    last_obs_value = float(recent['admissions'].iloc[-1])

    # Fallback if fewer than 3 observations
    if n_use < 3:
        forecast = last_obs_value
    else:
        y = recent['admissions'].values.astype(float)
        x = np.arange(n_use, dtype=float)

        # OLS: y = a + b*x
        x_mean = x.mean()
        y_mean = y.mean()
        Sxx = np.sum((x - x_mean) ** 2)
        Sxy = np.sum((x - x_mean) * (y - y_mean))

        if Sxx == 0:
            b = 0.0
            a = y_mean
        else:
            b = Sxy / Sxx
            a = y_mean - b * x_mean

        weeks_ahead = (target_end_date - last_obs_date).days / 7.0
        forecast = a + b * (n_use - 1 + weeks_ahead)
        forecast = max(0.0, forecast)

    # Write output
    with open('./working/prediction.json', 'w') as f:
        json.dump({"prediction": float(forecast)}, f)


if __name__ == '__main__':
    main()
```