

```python
#!/usr/bin/env python3
"""
Distance-weighted multi-analogue seasonal anchor with long-lag guard for weekly Texas influenza hospital admissions.

Mechanism:
- Compute a distance-weighted average of ALL prior-year rows within ±21 days of the anchor date
  (target_end_date - 365 days) as the target_anchor.
- Weight for each row = 1.0 / (1.0 + abs(date_diff_days)).
- Compute lag_days = (target_end_date - last_date).days.
- If lag_days > 100: the last observation is too far from the target to serve as a reliable
  level-shift proxy. The ratio between the current period and the prior-year same period spans
  a full seasonal cycle and is an unreliable multiplier. Use target_anchor directly.
- If lag_days <= 100: compute ratio = latest_admission / recent_anchor (where recent_anchor is
  the distance-weighted average of prior-year rows within ±21 days of last_date - 365 days).
  Clip ratio to [0.1, 5.0]. prediction = target_anchor * ratio.
- Fallback: if target_anchor is None (no prior-year rows within ±21 or ±35 days), use median of all admissions.
- Clip final prediction to 0.

Check trace (long_lag case, sample n085):
  target_end_date = 2024-11-16
  last_date = 2024-04-27
  lag_days = (2024-11-16 - 2024-04-27).days = 203 > 100
  target_ref_date = 2023-11-16
  Rows within ±21 days of 2023-11-16: 2023-11-18 (diff=2, weight=1/3, admissions=373)
  target_anchor ≈ 373
  Since lag_days > 100: prediction = target_anchor ≈ 373
  The 2024-04-27 value (150) is NOT used in any ratio computation.
"""

import json
import os
import numpy as np
import pandas as pd


def weighted_anchor(df, ref_date, tolerance_days=21):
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

        # Compute lag_days: how far the last observation is from the target
        lag_days = (target_end_date - last_date).days

        # Step 2: Compute target_ref_date = target_end_date - 365 days
        target_ref_date = target_end_date - pd.Timedelta(days=365)

        # Step 3: Find target_anchor with distance-weighted average
        target_anchor = weighted_anchor(df, target_ref_date, tolerance_days=21)
        if target_anchor is None:
            target_anchor = weighted_anchor(df, target_ref_date, tolerance_days=35)
        if target_anchor is None:
            # Fallback: median of all admissions
            prediction = float(df["admissions"].median())
            prediction = max(0.0, prediction)
            os.makedirs("./working", exist_ok=True)
            with open("./working/prediction.json", "w") as f:
                json.dump({"prediction": prediction}, f)
            return

        # Long-lag guard: if last observation is >100 days before target,
        # the ratio spans a full seasonal cycle and is unreliable.
        if lag_days > 100:
            prediction = target_anchor
        else:
            # Step 5: Compute recent_anchor
            recent_ref_date = last_date - pd.Timedelta(days=365)
            recent_anchor = weighted_anchor(df, recent_ref_date, tolerance_days=21)
            if recent_anchor is None:
                recent_anchor = weighted_anchor(df, recent_ref_date, tolerance_days=35)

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