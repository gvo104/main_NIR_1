

```python
#!/usr/bin/env python3
"""
Single-week ratio seasonal prediction for weekly Texas influenza hospital admissions.

Mechanism:
- Load history.csv, parse dates, sort ascending, filter rows where date <= target_end_date.
- If empty, prediction = 0.
- Find target_anchor: compute target_date = target_end_date - 365 days. Search for nearest row within ±14 days; if none, expand to ±28 days; if still none, use median of all admissions.
- Compute single-week ratio: take the last row (last_date, last_adm). Compute prior_year_date = last_date - 365 days. Find nearest row to prior_year_date within ±7 days. If found and its admissions > 0: ratio = last_adm / counterpart_adm.
- If ratio is finite and 0.1 <= ratio <= 5.0: prediction = target_anchor * ratio. Otherwise: prediction = target_anchor.
- prediction = max(0.0, prediction). Write {"prediction": prediction} to ./working/prediction.json.

Deviation from parent (n040):
- Replaced the 3-week smoothed ratio with a single-week ratio (last observation only).
- Rationale: n003 (single-week ratio) achieved MAE 360.65 while n040 (3-week smoothed) achieved 442.75.
  The 3-week window dilutes the most recent signal with older observations that may be in a different
  seasonal phase, causing the smoothed ratio to lag behind rapid seasonal transitions.

Check trace (short_lag case):
  last_date=2024-11-09, target_end=2024-11-23, lag=14 days
  target_anchor: nearest to 2023-11-23 -> 2023-11-25 (534)
  Single-week ratio: prior_year_date = 2024-11-09 - 365 = 2023-11-10
  Nearest row within ±7 days: 2023-11-11 (427)
  ratio = 182 / 427 ≈ 0.4262
  prediction = 534 * 0.4262 ≈ 227.6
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
        # Step 1: Find target_anchor
        target_anchor_value = None
        target_date = target_end_date - pd.Timedelta(days=365)
        for tolerance in (14, 28):
            row = find_nearest_row(df, target_date, tolerance_days=tolerance)
            if row is not None:
                target_anchor_value = float(row["admissions"])
                break

        if target_anchor_value is None:
            # Fallback: median of all admissions
            target_anchor_value = float(df["admissions"].median())

        # Step 2: Compute single-week ratio from the last row only
        last_date = df["date"].iloc[-1]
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