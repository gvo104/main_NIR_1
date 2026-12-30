

```python
#!/usr/bin/env python3
"""
Single-week ratio with momentum adjustment for weekly Texas influenza hospital admissions.

Mechanism:
- Load history, sort by date, filter to dates <= target_end_date.
- Find target_anchor: nearest row to (target_end_date - 365) within ±14 days; expand to ±28 if needed; fallback to median of all admissions.
- Compute single-week ratio: last row's admissions / its prior-year counterpart (date - 365, within ±7 days).
- base_prediction = anchor * ratio if ratio is valid (finite, in [0.1, 5.0]), else anchor.
- Momentum adjustment: if lag_days <= 28 AND len(df) >= 2:
    momentum = last_adm - second_last_adm
    prediction = base_prediction + 0.5 * momentum
  Otherwise (lag_days > 28 or insufficient rows): prediction = base_prediction.
- Clip to max(0.0, prediction).

Deviation from parent (n040):
- Replaced 3-week smoothed ratio with single-week ratio as specified by direction n040-d001.
- Added momentum adjustment (0.5x last weekly change) for short-lag origins (<=28 days).
- The momentum term is a minimal 2-point adjustment that captures near-term direction
  without the variance of fitting a trend line (which degraded MAE in n008/n019).

Check trace (long_lag case):
  last_date=2024-04-27, target_end=2024-11-16, lag_days=203
  target_anchor: nearest to 2023-11-16 -> 2023-11-18 (373)
  Single-week ratio: last row 2024-04-27 (150), counterpart 2023-04-29 (110)
  ratio = 150/110 ≈ 1.3636
  base_prediction = 373 * 1.3636 ≈ 508.64
  lag_days=203 > 28, so no momentum adjustment
  prediction ≈ 508.64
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

        # Step 2: Compute single-week ratio from last row vs its prior-year counterpart
        last_adm = float(df["admissions"].iloc[-1])
        prior_year_date = last_date - pd.Timedelta(days=365)
        counterpart = find_nearest_row(df, prior_year_date, tolerance_days=7)

        if counterpart is not None:
            counterpart_adm = float(counterpart["admissions"])
            if counterpart_adm > 0:
                ratio = last_adm / counterpart_adm
            else:
                ratio = None
        else:
            ratio = None

        # Step 3: Apply ratio or fallback to anchor
        if ratio is not None and np.isfinite(ratio) and 0.1 <= ratio <= 5.0:
            base_prediction = target_anchor_value * ratio
        else:
            base_prediction = target_anchor_value

        # Step 4: Momentum adjustment for short-lag origins
        if lag_days <= 28 and len(df) >= 2:
            second_last_adm = float(df["admissions"].iloc[-2])
            momentum = last_adm - second_last_adm
            prediction = base_prediction + 0.5 * momentum
        else:
            prediction = base_prediction

        prediction = max(0.0, float(prediction))

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```