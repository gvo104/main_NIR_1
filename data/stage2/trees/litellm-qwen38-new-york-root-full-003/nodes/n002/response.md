

```python
#!/usr/bin/env python3
"""
Recent Level (last observed value) forecasting for weekly NY influenza hospital admissions.

Mechanism:
- Short lag (gap <= 21 days): forecast = last observed admissions.
- Medium lag (22-60 days): forecast = mean of last 3 observations.
- Long lag (> 60 days): forecast = annual analogue (observation closest to target_end_date - 364 days).
- All forecasts clipped to nonnegative.

Applicability: Three-branch structure covers all gap regimes from 14 to 203+ days.
"""

import json
import os
import pandas as pd
import numpy as np


def main():
    # Read inputs
    with open('./input/task.json', 'r') as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task['target_end_date'])

    df = pd.read_csv('./input/history.csv', parse_dates=['date'])
    df = df.sort_values('date').reset_index(drop=True)

    last_date = df['date'].iloc[-1]
    gap_days = (target_end_date - last_date).days

    if gap_days <= 21:
        forecast = float(df['admissions'].iloc[-1])
    elif gap_days <= 60:
        n = min(3, len(df))
        forecast = float(df['admissions'].iloc[-n:].mean())
    else:
        # Annual analogue: target_end_date - 364 days (52 weeks)
        analogue_date = target_end_date - pd.Timedelta(days=364)
        diffs = (df['date'] - analogue_date).abs()
        idx = diffs.idxmin()
        forecast = float(df['admissions'].iloc[idx])

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write output
    os.makedirs('./working', exist_ok=True)
    with open('./working/prediction.json', 'w') as f:
        json.dump({"prediction": forecast}, f)


if __name__ == '__main__':
    main()
```