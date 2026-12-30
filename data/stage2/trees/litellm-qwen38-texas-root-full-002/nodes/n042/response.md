

```python
#!/usr/bin/env python3
"""
Single-point seasonal ratio blended with persistence for short-lag origins.

Mechanism:
- Compute target_ref = target_end_date - 365 days. Find the single row in
  history with date closest to target_ref (within ±14 days, expanding to
  ±28 if needed). Call this target_anchor.
- Compute recent_ref = last_date - 365 days. Find the single row in history
  with date closest to recent_ref (within ±14 days, expanding to ±28 if
  needed). Call this recent_anchor.
- ratio = latest_admission / recent_anchor, clipped to [0.1, 5.0].
  If recent_anchor == 0, ratio = 1.0.
- seasonal_ratio_pred = max(0, target_anchor * ratio).
- If target_lag_days <= 14: prediction = 0.5 * seasonal_ratio_pred + 0.5 * latest_admission.
- If target_lag_days > 14: prediction = seasonal_ratio_pred.
- Fallback: if target_anchor or recent_anchor is None, set seasonal_ratio_pred = latest_admission.

Applicability:
- For short-lag origins (≤14 days), the last observed value is a strong
  predictor of next week's admissions. Blending with the seasonal ratio
  at 50/50 reduces variance while retaining the seasonal adjustment.
- For longer-lag origins, the seasonal ratio alone is used as in the parent.

Deviation from plan: None. The implementation follows the planner direction
exactly.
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

        # Find recent_anchor
        recent_ref = last_date - pd.Timedelta(days=365)
        recent_anchor = find_nearest_anchor(df, recent_ref, max_days=14)

        # Fallback: if either anchor is None, use latest_admission
        if target_anchor is None or recent_anchor is None:
            seasonal_ratio_pred = latest_admission
        else:
            # Compute ratio
            if recent_anchor > 0:
                ratio = latest_admission / recent_anchor
                ratio = float(np.clip(ratio, 0.1, 5.0))
            else:
                ratio = 1.0

            # Compute seasonal ratio prediction
            seasonal_ratio_pred = max(0.0, target_anchor * ratio)

        # Blend based on lag
        if target_lag_days <= 14:
            prediction = 0.5 * seasonal_ratio_pred + 0.5 * latest_admission
        else:
            prediction = seasonal_ratio_pred

    # Ensure nonnegative
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```