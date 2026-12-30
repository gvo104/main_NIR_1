

```python
#!/usr/bin/env python3
"""
Prior-year seasonal analogue with latest-level ratio for weekly Texas influenza
hospital admissions forecasting.

Mechanism:
- Find the previous year's value at the target calendar date (target_anchor).
- Find the previous year's value at the latest available date (recent_anchor).
- Scale target_anchor by the ratio of latest admission to recent_anchor.
- This captures seasonal recurrence adjusted for current level.

Applicability:
- Works for both short-lag (recent data available) and long-lag (stale data)
  forecast origins.
- For long-lag, the ratio scales the prior-year seasonal anchor by the
  current level relative to the prior-year spring level.

No material deviations from the plan.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_row(df, target_date, tolerance_days=7):
    """Find the row in df whose date is nearest to target_date within tolerance_days."""
    if df.empty:
        return None
    diffs = (df['date'] - target_date).abs()
    idx = diffs.idxmin()
    if diffs[idx] <= pd.Timedelta(days=tolerance_days):
        return df.loc[idx]
    return None


def main():
    # Read inputs
    with open('./input/task.json', 'r') as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task['target_end_date'])

    df = pd.read_csv('./input/history.csv', parse_dates=['date'])
    df = df.sort_values('date').reset_index(drop=True)

    # Filter to rows <= target_end_date (safety; dates should already comply)
    df = df[df['date'] <= target_end_date].reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    else:
        last_date = df['date'].iloc[-1]
        latest_admission = float(df['admissions'].iloc[-1])

        # Find target_anchor: nearest row to target_end_date - 365 within 7 days
        # If none, try -364, then -366
        target_anchor = None
        for offset in (365, 364, 366):
            target_date = target_end_date - pd.Timedelta(days=offset)
            target_anchor = find_nearest_row(df, target_date, tolerance_days=7)
            if target_anchor is not None:
                break

        # Find recent_anchor: nearest row to last_date - 365 within 7 days
        # If none, try -364, then -366
        recent_anchor = None
        for offset in (365, 364, 366):
            recent_date = last_date - pd.Timedelta(days=offset)
            recent_anchor = find_nearest_row(df, recent_date, tolerance_days=7)
            if recent_anchor is not None:
                break

        if target_anchor is not None and recent_anchor is not None:
            target_anchor_value = float(target_anchor['admissions'])
            recent_anchor_value = float(recent_anchor['admissions'])

            if recent_anchor_value > 0:
                ratio = latest_admission / recent_anchor_value
                if np.isfinite(ratio) and 0.1 <= ratio <= 5.0:
                    prediction = target_anchor_value * ratio
                else:
                    prediction = target_anchor_value
            else:
                # Zero denominator: fall back to target_anchor_value
                prediction = target_anchor_value
        elif target_anchor is not None:
            # recent_anchor missing: use target_anchor_value directly
            prediction = float(target_anchor['admissions'])
        else:
            # target_anchor missing: median of rows within 28 days of target_end_date - 365
            ref_date = target_end_date - pd.Timedelta(days=365)
            window = df[
                (df['date'] >= ref_date - pd.Timedelta(days=28)) &
                (df['date'] <= ref_date + pd.Timedelta(days=28))
            ]
            if not window.empty:
                prediction = float(window['admissions'].median())
            else:
                prediction = float(df['admissions'].median())

        # Clip to nonnegative
        prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs('./working', exist_ok=True)
    with open('./working/prediction.json', 'w') as f:
        json.dump({"prediction": prediction}, f)


if __name__ == '__main__':
    main()
```