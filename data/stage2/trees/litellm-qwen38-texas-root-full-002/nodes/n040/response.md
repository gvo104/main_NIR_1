

```python
#!/usr/bin/env python3
"""
Smoothed-ratio seasonal prediction without trend blend or damping for weekly Texas influenza hospital admissions.

Mechanism:
- Load history, sort by date, filter to dates <= target_end_date.
- Find target_anchor: nearest row to (target_end_date - 365) within ±14 days; expand to ±28 if needed; fallback to median of all admissions.
- Compute smoothed ratio: take the last min(3, n) rows. For each, find its prior-year counterpart (date - 365, within ±7 days).
  If >= 2 counterparts found: ratio = mean(current values) / mean(counterpart values).
  If exactly 1 counterpart: ratio = that row's value / its counterpart value.
  If 0 counterparts: ratio = None.
- If ratio is valid (finite, in [0.1, 5.0]): prediction = target_anchor_value * ratio.
- Otherwise: prediction = target_anchor_value.
- No damping, no trend blend, regardless of lag_days.
- Clip to max(0, prediction).

Deviation from parent (n019):
- Removed OLS trend blend (50/50 for short lag) which degraded MAE (n003 MAE 360.65 vs n019 MAE 479.32).
- Removed ratio damping for long lag which biased predictions toward prior-year level.
- Replaced single-week ratio with 3-week smoothed ratio to reduce noise while preserving signal.

Check trace (short_lag case):
  last_date=2024-11-09, target_end=2024-11-23, lag=14 days
  target_anchor: nearest to 2023-11-23 -> 2023-11-25 (534)
  Last 3 rows: (2024-11-09, 182), (2024-11-02, 95), (2024-10-26, 63)
  Prior-year counterparts found for all 3 (within ±7 days of date-365)
  ratio = mean(182, 95, 63) / mean(c1, c2, c3)
  prediction = 534 * ratio (finite nonnegative)
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_row(df, target_date, tolerance_days=7):
    """Find the row in df whose date is nearest to target_date within tolerance_days."""
    if df.empty:
        return None
    diffs = (df["date"] - target_date).abs()
    idx = diffs.idxmin()
    if diffs[idx] <= pd.Timedelta(days=tolerance_days):
        return df.loc[idx]
    return None


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df = df[df["date"] <= target_end_date].reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        lag_days = (target_end_date - last_date).days

        # Step 1: Find target_anchor
        target_anchor_value = None
        for tolerance in (14, 28):
            target_date = target_end_date - pd.Timedelta(days=365)
            row = find_nearest_row(df, target_date, tolerance_days=tolerance)
            if row is not None:
                target_anchor_value = float(row["admissions"])
                break

        if target_anchor_value is None:
            # Fallback: median of all admissions
            target_anchor_value = float(df["admissions"].median())

        # Step 2: Compute smoothed ratio from last min(3, n) rows
        n = len(df)
        window_size = min(3, n)
        recent = df.iloc[-window_size:].reset_index(drop=True)

        current_values = []
        counterpart_values = []

        for i in range(len(recent)):
            row_date = recent["date"].iloc[i]
            row_adm = float(recent["admissions"].iloc[i])
            prior_year_date = row_date - pd.Timedelta(days=365)
            counterpart = find_nearest_row(df, prior_year_date, tolerance_days=7)
            if counterpart is not None:
                current_values.append(row_adm)
                counterpart_values.append(float(counterpart["admissions"]))

        n_counterparts = len(counterpart_values)

        if n_counterparts >= 2:
            mean_current = float(np.mean(current_values))
            mean_counterpart = float(np.mean(counterpart_values))
            if mean_counterpart > 0:
                ratio = mean_current / mean_counterpart
            else:
                ratio = None
        elif n_counterparts == 1:
            if counterpart_values[0] > 0:
                ratio = current_values[0] / counterpart_values[0]
            else:
                ratio = None
        else:
            ratio = None

        # Step 3: Apply ratio or fallback to anchor
        if ratio is not None and np.isfinite(ratio) and 0.1 <= ratio <= 5.0:
            prediction = target_anchor_value * ratio
        else:
            prediction = target_anchor_value

        prediction = max(0.0, float(prediction))

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```