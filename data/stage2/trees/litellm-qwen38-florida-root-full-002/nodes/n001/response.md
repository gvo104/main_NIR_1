

```python
"""
Annual Analogue forecast for weekly Florida influenza hospital admissions.

Mechanism: Compute lookup_date = target_end_date - 364 days (52 weeks, preserves Saturday).
Search history for that exact date. If found, forecast = its admissions value.
Fallback: if not found, search ±14 days for nearest available date; if still not found,
use median of all history values.

Applicability: Works for both short and long lag regimes since it only requires
the prior year's same-week data to be in history (guaranteed for all 35 origins
given 83+ rows spanning ~16 months).

No training, no fitting. Deterministic.
"""

import json
import os
import pandas as pd


def main():
    # Read task.json
    with open('./input/task.json', 'r') as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task['target_end_date'])

    # Read history.csv
    df = pd.read_csv('./input/history.csv', parse_dates=['date'])
    df = df.sort_values('date').reset_index(drop=True)

    # Compute lookup date: 364 days (52 weeks) before target_end_date
    lookup_date = target_end_date - pd.Timedelta(days=364)

    # Primary: exact date match
    exact_match = df[df['date'] == lookup_date]

    if len(exact_match) > 0:
        forecast = float(exact_match.iloc[0]['admissions'])
    else:
        # Fallback 1: search ±14 days for nearest available date
        lower = lookup_date - pd.Timedelta(days=14)
        upper = lookup_date + pd.Timedelta(days=14)
        mask = (df['date'] >= lower) & (df['date'] <= upper)
        candidates = df[mask].copy()

        if len(candidates) > 0:
            candidates['distance'] = (candidates['date'] - lookup_date).abs()
            candidates = candidates.sort_values('distance')
            forecast = float(candidates.iloc[0]['admissions'])
        else:
            # Fallback 2: median of all history values
            forecast = float(df['admissions'].median())

    # Ensure nonnegative
    forecast = max(0.0, forecast)

    # Write output
    os.makedirs('./working', exist_ok=True)
    with open('./working/prediction.json', 'w') as f:
        json.dump({"prediction": forecast}, f)


if __name__ == '__main__':
    main()
```