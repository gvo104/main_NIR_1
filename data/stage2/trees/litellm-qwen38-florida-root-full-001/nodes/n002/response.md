

```python
"""
Naive Last Value with annual analogue fallback for weekly Florida influenza
hospital admissions forecasting.

Mechanism:
- If the gap between the last observation date and target_end_date is <= 60 days,
  use the last observed admissions value (captures current level and momentum).
- If gap > 60 days, fall back to the annual analogue: find the observation
  closest to (target_end_date - 364 days) in history and use its value.
- If no observation is within 14 days of the analogue date, use the median
  of all observations as a final fallback.

Applicability: Works well for short-lag origins where recent data reflects
the current seasonal phase. For long-lag origins (data ends months before
target), the annual analogue provides a seasonally-appropriate estimate.

No material deviation from the planner direction.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open('./input/task.json', 'r') as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task['target_end_date'])

    # Read history
    df = pd.read_csv('./input/history.csv', parse_dates=['date'])
    df = df.sort_values('date').reset_index(drop=True)

    # Get last observation
    last_date = df.iloc[-1]['date']
    last_value = df.iloc[-1]['admissions']

    # Compute gap in calendar days
    gap = (target_end_date - last_date).days

    if gap <= 60:
        # Short lag: use the most recent observed value
        prediction = float(last_value)
    else:
        # Long lag: use annual analogue
        analogue_target = target_end_date - pd.Timedelta(days=364)

        # Find the row whose date is closest to the analogue target
        date_diffs = (df['date'] - analogue_target).abs()
        idx = date_diffs.idxmin()
        min_diff_days = date_diffs[idx].days

        if min_diff_days <= 14:
            prediction = float(df.iloc[idx]['admissions'])
        else:
            # Final fallback: median of all observations
            prediction = float(np.median(df['admissions'].values))

    # Ensure finite and nonnegative
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs('./working', exist_ok=True)
    with open('./working/prediction.json', 'w') as f:
        json.dump({"prediction": prediction}, f)


if __name__ == '__main__':
    main()
```