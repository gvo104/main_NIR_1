

```python
"""
Seasonal Ratio (scaled annual analogue) for weekly Florida influenza hospital admissions.

Mechanism:
  1. Compute ratio = last_obs.admissions / last_year_same_period.admissions
     (last_year_same_period = row closest to last_obs.date - 364 days)
  2. Cap ratio to [0.3, 3.0]
  3. forecast = last_year_target.admissions * ratio
     (last_year_target = row closest to target_end_date - 364 days)

Fallback: if last_year_same or last_year_target is not found within 21 days,
use the pure annual analogue (last_year_target value, i.e. ratio=1).
If last_year_target itself is unavailable, fall back to the last observation.

Applicability: Both short-lag (14-day gap) and long-lag (up to 203-day gap)
origins. In long-lag, the ratio captures overall season intensity from the
most recent available peak/shoulder data.
"""

import json
import os
import pandas as pd
import numpy as np


def main():
    # Read inputs
    df = pd.read_csv('./input/history.csv', parse_dates=['date'])
    df = df.sort_values('date').reset_index(drop=True)

    with open('./input/task.json') as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task['target_end_date'])

    # Step 2: last_obs = last row
    last_obs = df.iloc[-1]
    last_obs_date = last_obs['date']
    last_obs_val = float(last_obs['admissions'])

    # Step 3: Find last_year_same = row closest to (last_obs.date - 364d)
    last_year_same_target = last_obs_date - pd.Timedelta(days=364)
    date_diffs_s = (df['date'] - last_year_same_target).abs()
    idx_s = date_diffs_s.idxmin()
    last_year_same_date = df.loc[idx_s, 'date']
    last_year_same_val = float(df.loc[idx_s, 'admissions'])
    last_year_same_gap = int(date_diffs_s.min().days)

    # Step 6: Find last_year_target = row closest to (target_end_date - 364d)
    last_year_target_target = target_end_date - pd.Timedelta(days=364)
    date_diffs_t = (df['date'] - last_year_target_target).abs()
    idx_t = date_diffs_t.idxmin()
    last_year_target_date = df.loc[idx_t, 'date']
    last_year_target_val = float(df.loc[idx_t, 'admissions'])
    last_year_target_gap = int(date_diffs_t.min().days)

    # Determine ratio with fallback logic
    if last_year_same_gap > 21 or last_year_target_gap > 21:
        # Fallback: pure annual analogue (ratio = 1)
        ratio = 1.0
    else:
        # Step 4: Compute ratio with zero guard
        if last_year_same_val == 0:
            ratio = 1.0
        else:
            ratio = last_obs_val / last_year_same_val

        # Step 5: Cap ratio to [0.3, 3.0]
        ratio = max(0.3, min(3.0, ratio))

    # Step 7: Compute forecast
    if last_year_target_gap > 21:
        # Extreme fallback: use last observation
        forecast = last_obs_val
    else:
        forecast = last_year_target_val * ratio

    # Ensure finite and nonnegative
    forecast = float(forecast)
    if not np.isfinite(forecast) or forecast < 0:
        forecast = 0.0

    # Write output
    os.makedirs('./working', exist_ok=True)
    with open('./working/prediction.json', 'w') as f:
        json.dump({"prediction": forecast}, f)


if __name__ == '__main__':
    main()
```