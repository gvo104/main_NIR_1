

```python
#!/usr/bin/env python3
"""
Recent Linear Trend Extrapolation for weekly US influenza hospital admissions.

Mechanism:
- Short-lag regime (target within 28 days of last observation): Fit OLS linear
  trend on the last min(8, len) observations, extrapolate to target date.
- Long-lag regime (target > 28 days from last observation): Fall back to
  annual analogue (observation closest to target_end_date - 364 days, i.e.
  same calendar week 52 weeks prior).
- If fewer than 3 observations available, use the latest observation value.

Applicability: Best when recent data captures the current seasonal trajectory.
For long lags the seasonal pattern from the prior year is the most informative
signal.

Deviation from check example: The check illustrates N=6 for clarity, but the
implementation uses N=min(8, len(history)) as specified in the instructions.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open('./input/task.json', 'r') as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task['target_end_date'])

    history = pd.read_csv('./input/history.csv', parse_dates=['date'])
    history = history.sort_values('date').reset_index(drop=True)

    n = len(history)

    if n == 0:
        prediction = 0.0
    elif n < 3:
        prediction = float(history['admissions'].iloc[-1])
    else:
        last_obs_date = history['date'].iloc[-1]
        gap_days = (target_end_date - last_obs_date).days

        if gap_days > 28:
            # Annual analogue fallback: find observation closest to
            # target_end_date minus 52 weeks (364 days, preserving day-of-week)
            target_last_year = target_end_date - pd.Timedelta(days=364)
            diffs = (history['date'] - target_last_year).abs()
            idx = diffs.idxmin()
            prediction = float(history['admissions'].iloc[idx])
        else:
            # Linear trend extrapolation on last N observations
            N = min(8, n)
            window = history.iloc[-N:].reset_index(drop=True)

            t = np.arange(N, dtype=float)
            y = window['admissions'].values.astype(float)

            first_of_window = window['date'].iloc[0]
            t_target = (target_end_date - first_of_window).days / 7.0

            # OLS: y = a + b*t
            t_mean = t.mean()
            y_mean = y.mean()

            S_tt = np.sum((t - t_mean) ** 2)
            S_ty = np.sum((t - t_mean) * (y - y_mean))

            if S_tt == 0:
                # Degenerate case (all t identical, impossible with N>=2)
                prediction = max(0.0, y_mean)
            else:
                b = S_ty / S_tt
                a = y_mean - b * t_mean
                prediction = max(0.0, a + b * t_target)

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs('./working', exist_ok=True)
    with open('./working/prediction.json', 'w') as f:
        json.dump({"prediction": prediction}, f)


if __name__ == '__main__':
    main()
```