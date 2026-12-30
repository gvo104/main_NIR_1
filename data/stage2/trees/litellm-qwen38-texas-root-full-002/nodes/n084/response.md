

```python
#!/usr/bin/env python3
"""
Narrow seasonal anchor window (±7 days) for weekly Texas influenza hospital admissions.

Mechanism:
- Compute target_ref_date = target_end_date - 365 days.
- Find target_anchor as a distance-weighted average of prior-year rows within ±7 days
  of target_ref_date. Weight = 1.0 / (1.0 + abs(date_diff_days)).
  If no rows within ±7 days, expand to ±14 days. If still none, use median of all admissions.
- Compute recent_ref_date = last_observed_date - 365 days.
- Find recent_anchor the same way (±7 days primary, ±14 days fallback).
- ratio = latest_admission / recent_anchor, clipped to [0.1, 5.0].
- prediction = target_anchor * ratio, clipped to 0.
- If recent_anchor is zero/non-finite/None, use target_anchor directly.

Rationale:
- The parent used ±21-day windows which included prior-year rows from different phases
  of the seasonal curve, biasing the weighted anchor away from the nearest date.
- A ±7-day window centers on the closest observation, reducing bias when the prior-year
  season changes rapidly (e.g., 2023-11-11=427 vs 2023-11-25=534, a 25% change over 14 days).
- The ancestor n003 (single nearest row, MAE 360.65) outperformed the parent's
  multi-analogue approach (MAE 373.36), confirming proximity matters more than averaging
  in steep seasonal phases.

Check trace (short_lag case):
  target_end_date = 2024-11-23
  target_ref_date = 2024-11-23 - 365 = 2023-11-23
  Rows within ±7 days of 2023-11-23 (window 2023-11-16 to 2023-11-30):
    2023-11-25: diff=2, weight=1/3, admissions=534
    (2023-11-11 is 12 days away, excluded)
  target_anchor = 534

  last_date = 2024-11-09, latest_admission = 182
  recent_ref_date = 2024-11-09 - 365 = 2023-11-09
  Rows within ±7 days of 2023-11-09 (window 2023-11-02 to 2023-11-16):
    2023-11-11: diff=2, weight=1/3, admissions=427
  recent_anchor = 427

  ratio = 182 / 427 ≈ 0.426 (within [0.1, 5.0])
  prediction = 534 * 0.426 ≈ 227.5
"""

import json
import os
import numpy as np
import pandas as pd


def weighted_anchor(df, ref_date, tolerance_days=7):
    """
    Compute distance-weighted average of admissions for rows within tolerance_days of ref_date.
    Weight = 1.0 / (1.0 + abs(date_diff_days)) for each row.
    Returns None if no rows found in the window.
    """
    mask = (df["date"] >= ref_date - pd.Timedelta(days=tolerance_days)) & (
        df["date"] <= ref_date + pd.Timedelta(days=tolerance_days)
    )
    window = df[mask]

    if window.empty:
        return None

    date_diffs = (window["date"] - ref_date).abs().dt.total_seconds() / 86400.0
    weights = 1.0 / (1.0 + date_diffs.values.astype(float))
    values = window["admissions"].values.astype(float)

    total_weight = weights.sum()
    if total_weight == 0:
        return None

    return float(np.average(values, weights=weights))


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
        latest_admission = float(df["admissions"].iloc[-1])

        # Step 2: Compute target_ref_date = target_end_date - 365 days
        target_ref_date = target_end_date - pd.Timedelta(days=365)

        # Step 3: Find target_anchor with distance-weighted average (±7 days primary, ±14 fallback)
        target_anchor = weighted_anchor(df, target_ref_date, tolerance_days=7)
        if target_anchor is None:
            target_anchor = weighted_anchor(df, target_ref_date, tolerance_days=14)
        if target_anchor is None:
            # Fallback: median of all admissions
            prediction = float(df["admissions"].median())
            prediction = max(0.0, prediction)
            os.makedirs("./working", exist_ok=True)
            with open("./working/prediction.json", "w") as f:
                json.dump({"prediction": prediction}, f)
            return

        # Step 5: Compute recent_anchor (±7 days primary, ±14 fallback)
        recent_ref_date = last_date - pd.Timedelta(days=365)
        recent_anchor = weighted_anchor(df, recent_ref_date, tolerance_days=7)
        if recent_anchor is None:
            recent_anchor = weighted_anchor(df, recent_ref_date, tolerance_days=14)

        # Steps 6-8: Compute prediction using ratio
        if (
            recent_anchor is not None
            and recent_anchor > 0
            and np.isfinite(recent_anchor)
        ):
            ratio = latest_admission / recent_anchor
            if np.isfinite(ratio) and 0.1 <= ratio <= 5.0:
                prediction = target_anchor * ratio
            else:
                prediction = target_anchor
        else:
            # recent_anchor is zero, None, or non-finite: use target_anchor directly
            prediction = target_anchor

        # Step 9: Clip to nonnegative
        prediction = max(0.0, float(prediction))

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```