

```python
"""
Additive spring-shift adjustment for long-lag origins.

Mechanism:
- For short-lag origins (target_lag_days <= 28): trend-aware persistence (same as parent).
- For long-lag origins (target_lag_days > 28):
  1. Compute the seasonal anchor exactly as the parent does (nearest row to target_end_date - 364 days,
     nearest before/after mean when no row within 14 days, day-of-year fallback for short history,
     overall mean or 0 when no row exists).
  2. Let L be the last finite row. Let B be the row closest to L.date - 364 days.
  3. If B exists within 28 days of L.date - 364 days: prediction = anchor + 0.25 * (L.value - B.value).
  4. Otherwise: prediction = anchor.
  5. If the anchor is not finite, use the overall mean as fallback anchor before applying the shift.
  6. If L or B is missing, do not shift.
  7. If no history exists, prediction = 0.

The shift captures level changes in the most recent season relative to the prior year,
which the pure seasonal anchor discards. The 0.25 damping factor keeps the adjustment
conservative when the shift is absent or small.

No material deviation from the planner direction.
"""

import json
import os
import numpy as np
import pandas as pd
from datetime import timedelta


def compute_seasonal_anchor(df, target_end_date):
    """Compute the seasonal anchor as in the parent implementation."""
    target_minus_52w = target_end_date - timedelta(days=364)

    if len(df) >= 53:
        date_diff_days = (df["date"] - target_minus_52w).dt.days.abs()
        closest_idx = date_diff_days.idxmin()
        closest_diff = int(date_diff_days.loc[closest_idx])

        if closest_diff <= 14:
            return float(df.loc[closest_idx, "admissions"])
        else:
            before = df[df["date"] < target_minus_52w]
            after = df[df["date"] > target_minus_52w]

            if len(before) > 0 and len(after) > 0:
                val_before = float(before.iloc[-1]["admissions"])
                val_after = float(after.iloc[0]["admissions"])
                return (val_before + val_after) / 2.0
            elif len(before) > 0:
                return float(before.iloc[-1]["admissions"])
            elif len(after) > 0:
                return float(after.iloc[0]["admissions"])
            else:
                return float(df["admissions"].mean())
    else:
        # Fallback for short history: day-of-year matching with wrap-around
        target_doy = target_end_date.dayofyear
        df_doy = df["date"].dt.dayofyear
        doy_diff = (df_doy - target_doy).abs()
        doy_diff_wrapped = np.minimum(doy_diff, 365 - doy_diff)

        mask = doy_diff_wrapped <= 10
        if mask.sum() > 0:
            return float(df.loc[mask, "admissions"].mean())
        else:
            return float(df["admissions"].mean())


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Keep only rows with date <= issue_date and finite admissions
    df = df[df["date"] <= issue_date].reset_index(drop=True)
    df = df[np.isfinite(df["admissions"])].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_obs_date).days

        if target_lag_days <= 28:
            # Short-lag branch: trend-aware persistence
            recent = df["admissions"].dropna().tail(3).values

            if len(recent) >= 3:
                obs = recent
                d1 = obs[-2] - obs[-3]
                d2 = obs[-1] - obs[-2]

                if np.sign(d1) == np.sign(d2) and abs(d1) > 10 and abs(d2) > 10:
                    prediction = float(obs[-1] + d2)
                else:
                    prediction = float(obs[-1])
            elif len(recent) >= 1:
                prediction = float(recent.mean())
            else:
                prediction = 0.0
        else:
            # Long-lag branch: seasonal anchor + spring-shift
            anchor = compute_seasonal_anchor(df, target_end_date)

            # Safety: if anchor is not finite, use overall mean as fallback
            if not np.isfinite(anchor):
                anchor = float(df["admissions"].mean())

            # Compute the shift
            shift = 0.0
            L = df.iloc[-1]  # last finite row
            L_date = L["date"]
            L_value = float(L["admissions"])

            # Find B: row closest to L.date - 364 days
            L_minus_52w = L_date - timedelta(days=364)
            date_diff_L = (df["date"] - L_minus_52w).dt.days.abs()
            closest_idx_L = date_diff_L.idxmin()
            closest_diff_L = int(date_diff_L.loc[closest_idx_L])

            if closest_diff_L <= 28:
                B_value = float(df.loc[closest_idx_L, "admissions"])
                shift = 0.25 * (L_value - B_value)

            prediction = anchor + shift

    # Enforce nonnegative and finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```