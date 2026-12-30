

```python
#!/usr/bin/env python3
"""
Geometric-mean blend of YoY growth and persistence for short-lag origins,
for weekly Texas influenza hospital admissions forecasting.

Mechanism:
- Compute target_lag_days = (target_end_date - last_date).days.
- If target_lag_days <= 14 (short-lag):
  1. Find target_anchor: nearest row to (target_end_date - 365), within ±14 days,
     expand to ±28. Fallback: median of admissions.
  2. Find recent_anchor: nearest row to (last_date - 365), within ±14 days,
     expand to ±28. Fallback: median of first 52 rows or overall median.
  3. P_yoy = target_anchor * (latest / recent_anchor), clipped to [0, inf].
     If recent_anchor == 0, P_yoy = latest.
  4. P_persist = latest.
  5. prediction = sqrt(max(0, P_yoy) * P_persist).
     If P_yoy is 0, prediction = 0.
- If target_lag_days > 14 (long-lag): use parent's method unchanged:
  - ratio = latest / recent_anchor, clipped to [0.1, 5.0]. If recent_anchor == 0, ratio = 1.0.
  - prediction = max(0, target_anchor * sqrt(ratio)).

Applicability:
- For short-lag origins, the prior-year week-over-week growth rate can be extreme
  (sharp spike or dip in that specific week last year). Blending with persistence
  via geometric mean regularizes toward the recent level, reducing MAE on origins
  where the prior-year growth rate was an outlier.
- For long-lag origins, the cross-seasonal ratio is noisier, so geometric shrinkage
  (ratio^0.5) is applied as in the parent.

Deviation from plan: None. The implementation follows the planner direction exactly.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_anchor(df, ref_date, max_days=14):
    """Find the single row in df with date closest to ref_date within max_days.
    If none within max_days, expand to 2*max_days. If still none, return None."""
    window = df[
        (df["date"] >= ref_date - pd.Timedelta(days=max_days))
        & (df["date"] <= ref_date + pd.Timedelta(days=max_days))
    ]
    if not window.empty:
        closest_idx = (window["date"] - ref_date).abs().idxmin()
        return float(df.loc[closest_idx, "admissions"])

    window = df[
        (df["date"] >= ref_date - pd.Timedelta(days=2 * max_days))
        & (df["date"] <= ref_date + pd.Timedelta(days=2 * max_days))
    ]
    if not window.empty:
        closest_idx = (window["date"] - ref_date).abs().idxmin()
        return float(df.loc[closest_idx, "admissions"])

    return None


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter to rows <= target_end_date (safety)
    df = df[df["date"] <= target_end_date].reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        latest_admission = float(df["admissions"].iloc[-1])

        target_lag_days = (target_end_date - last_date).days

        # Find target_anchor
        target_ref = target_end_date - pd.Timedelta(days=365)
        target_anchor = find_nearest_anchor(df, target_ref, max_days=14)
        if target_anchor is None:
            target_anchor = float(df["admissions"].median())

        # Find recent_anchor
        recent_ref = last_date - pd.Timedelta(days=365)
        recent_anchor = find_nearest_anchor(df, recent_ref, max_days=14)
        if recent_anchor is None:
            if len(df) >= 52:
                recent_anchor = float(df["admissions"].iloc[:52].median())
            else:
                recent_anchor = float(df["admissions"].median())

        if target_lag_days <= 14:
            # Short-lag: geometric mean blend of YoY growth and persistence
            if recent_anchor > 0:
                P_yoy = target_anchor * (latest_admission / recent_anchor)
            else:
                P_yoy = latest_admission

            P_persist = latest_admission

            if P_yoy <= 0:
                prediction = 0.0
            else:
                prediction = float(np.sqrt(P_yoy * P_persist))
        else:
            # Long-lag: parent's method with geometric shrinkage
            if recent_anchor > 0:
                ratio = latest_admission / recent_anchor
                ratio = float(np.clip(ratio, 0.1, 5.0))
            else:
                ratio = 1.0

            prediction = max(0.0, target_anchor * np.sqrt(ratio))

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```