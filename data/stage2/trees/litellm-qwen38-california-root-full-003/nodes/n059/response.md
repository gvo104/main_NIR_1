

```python
"""
Local Mean Seasonal Anchor (±7-day window around 52-weeks-prior) for Weekly Flu Admissions

Mechanism:
- Computes target_minus_52w = target_end_date - 364 days.
- Seasonal anchor = mean of all rows with dates within [target_minus_52w - 7d, target_minus_52w + 7d].
- If no rows fall in that window, falls back to:
  (a) interpolation between nearest rows bracketing target_minus_52w (if >= 53 rows),
  (b) day-of-year matching (±10 days),
  (c) overall mean of all rows.

- Short-lag branch (target within 28 days of last observation, >= 3 rows):
  1. Fit OLS linear regression to the last 6 observations (minimum 3).
  2. Compute corrected trend prediction: steps = target_lag_days // 7,
     predict at x = n + steps - 1.
  3. prediction = 0.7 * trend_pred + 0.3 * seasonal_anchor.
  4. If fewer than 3 rows: use seasonal_anchor alone; if no seasonal match, use mean.

- Long-lag branch (target more than 28 days from last observation):
  prediction = seasonal_anchor directly.

Applicability:
- Averaging rows within a ±7-day window around the 52-weeks-prior date reduces
  sensitivity to single-week reporting anomalies compared to a single-point anchor.
  The 0.7/0.3 blend in the short-lag branch retains the parent's trend-dominant
  weighting while using the smoothed seasonal reference.

Deviation from planner check: The planner noted that 2023-11-11 (231) is 14 days
from 2023-11-25 and thus outside the ±7 window. In the check input, only
2023-11-25 (459) falls within the window, so seasonal_anchor = 459. The final
prediction is 0.7 * trend_pred + 0.3 * 459, which is finite and nonnegative.
"""

import json
import os
import numpy as np
import pandas as pd
from datetime import timedelta


def find_seasonal_anchor(df, target_end_date):
    """Compute the local-mean seasonal anchor: mean of rows within ±7 days of
    target_end_date - 364 days. Falls back to interpolation, day-of-year matching,
    or overall mean if no rows are in the window."""
    target_minus_52w = target_end_date - timedelta(days=364)

    if len(df) == 0:
        return None

    # Step 1-3: Check for rows within ±7 days of target_minus_52w
    window_start = target_minus_52w - timedelta(days=7)
    window_end = target_minus_52w + timedelta(days=7)
    mask = (df["date"] >= window_start) & (df["date"] <= window_end)

    if mask.sum() > 0:
        return float(df.loc[mask, "admissions"].mean())

    # Step 4: Fallback chain (same as parent)
    # (a) Interpolation between nearest rows (if >= 53 rows)
    if len(df) >= 53:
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

    # (b) Day-of-year matching with wrap-around (±10 days)
    target_doy = target_end_date.dayofyear
    df_doy = df["date"].dt.dayofyear
    doy_diff = (df_doy - target_doy).abs()
    doy_diff_wrapped = np.minimum(doy_diff, 365 - doy_diff)

    mask_doy = doy_diff_wrapped <= 10
    if mask_doy.sum() > 0:
        return float(df.loc[mask_doy, "admissions"].mean())

    # (c) Overall mean
    return float(df["admissions"].mean())


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_obs_date).days

        if target_lag_days <= 28 and len(df) >= 3:
            # Short-lag: corrected trend + local-mean seasonal anchor blend (0.7/0.3)
            n = min(6, len(df))
            recent = df.iloc[-n:]
            y = recent["admissions"].values.astype(float)
            x = np.arange(n, dtype=float)

            # OLS: y = intercept + slope * x
            slope, intercept = np.polyfit(x, y, 1)

            # Corrected trend: account for actual multi-week lag
            steps = max(0, target_lag_days // 7)
            x_pred = n + steps - 1
            trend_pred = intercept + slope * x_pred

            # Local-mean seasonal anchor
            seasonal_anchor = find_seasonal_anchor(df, target_end_date)

            if seasonal_anchor is not None:
                prediction = 0.7 * trend_pred + 0.3 * seasonal_anchor
            else:
                prediction = trend_pred

        elif target_lag_days <= 28 and len(df) < 3:
            # Fewer than 3 rows: use seasonal anchor or mean
            seasonal_anchor = find_seasonal_anchor(df, target_end_date)
            if seasonal_anchor is not None:
                prediction = seasonal_anchor
            else:
                prediction = float(df["admissions"].mean())

        else:
            # Long-lag: seasonal anchor directly
            seasonal_anchor = find_seasonal_anchor(df, target_end_date)
            if seasonal_anchor is not None:
                prediction = seasonal_anchor
            else:
                prediction = float(df["admissions"].mean())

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