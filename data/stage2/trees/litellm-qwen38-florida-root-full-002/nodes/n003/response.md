

```python
"""
Seasonal Climatology (multi-year same-week average) for weekly Florida influenza
hospital admissions.

Mechanism: Determine target month M and week-of-month W from target_end_date
(W = ceil(day_of_month / 7), since dates are Saturdays). Find all history rows
where month=M and week-of-month=W. Forecast = mean of their admissions.

Fallback: if only 1 match, use that value; if 0 matches, fall back to annual
analogue (target_end_date - 364 days). If that also doesn't exist, use the
overall mean of available history.

Note: The planner's check example cited 2022-11-19 as 517, but the released
CSV shows 518. The program reads actual values from the input file at runtime,
so the correct value from the data is used.
"""

import json
import math
import os
import pandas as pd


def week_of_month(day_of_month):
    """Compute week-of-month as ceil(day_of_month / 7)."""
    return math.ceil(day_of_month / 7)


def main():
    # Read task.json
    with open('./input/task.json', 'r') as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task['target_end_date'])

    # Read history
    df = pd.read_csv('./input/history.csv', parse_dates=['date'])

    # Determine target month and week-of-month
    M = target_end_date.month
    W = week_of_month(target_end_date.day)

    # Add month and week-of-month columns to history
    df['month'] = df['date'].dt.month
    df['dom'] = df['date'].dt.day
    df['wom'] = df['dom'].apply(week_of_month)

    # Find all rows matching target month and week-of-month
    matches = df[(df['month'] == M) & (df['wom'] == W)]

    if len(matches) > 0:
        prediction = float(matches['admissions'].mean())
    else:
        # Fallback: annual analogue (target_end_date - 364 days)
        annual_date = target_end_date - pd.Timedelta(days=364)
        annual_match = df[df['date'] == annual_date]
        if len(annual_match) > 0:
            prediction = float(annual_match['admissions'].iloc[0])
        else:
            # Further fallback: overall mean of available history
            prediction = float(df['admissions'].mean())

    # Ensure finite and nonnegative
    if not math.isfinite(prediction):
        prediction = float(df['admissions'].mean())
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs('./working', exist_ok=True)
    with open('./working/prediction.json', 'w') as f:
        json.dump({"prediction": prediction}, f)


if __name__ == '__main__':
    main()
```