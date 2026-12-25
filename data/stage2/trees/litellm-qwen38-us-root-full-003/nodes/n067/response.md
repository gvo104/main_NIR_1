

```python
#!/usr/bin/env python3
"""
Short-Trend Extrapolation with Seasonal Anchor for weekly US influenza hospital admissions.

Mechanism:
- Compute gap_days = (target_end_date - last_obs_date).days
- Find the annual analogue: the row in history closest to (target_end_date - 364 days) within 28-day tolerance.
- Short-lag (gap_days <= 28):
    Take the last min(3, n) observations. Fit OLS with x = [0, 1, ..., k-1] and y = admissions.
    Compute x_target = (target_end_date - first_of_k_date).days / 7.0.
    trend_pred = intercept + slope * x_target.
    If slope < 0, use last_obs instead of trend_pred (fallback for declining phase).
    If has_analogue: w_persist = 0.5 + 0.01*(28 - gap_days);
        prediction = w_persist * trend_pred + (1 - w_persist) * analogue_admissions.
    Else: prediction = trend_pred (or last_obs if slope < 0).
- Long-lag (gap_days > 28): prediction = analogue (unchanged from parent).
- Fallback: if n < 3, use last_obs as the persistence component (reduces to parent behavior).
- Clip to nonnegative finite.

Applicability: The parent's recency-weighted persistence (MAE 5087) uses only the last
observation level. When the season is accelerating (strong positive slope over recent weeks),
a 3-week OLS trend extrapolation better captures the trajectory. Blending with the annual
analogue at the same 0.64/0.36 weight (for gap=14) anchors the forecast to seasonal norm,
preventing over-extrapolation. When the slope is negative (declining phase), the method
falls back to the last observation, preserving the parent's behavior in that regime.

Deviation from parent: Replaces the pure last_obs persistence component in the short-lag
branch with a 3-week OLS trend extrapolation. The seasonal blending weights and long-lag
branch remain unchanged.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    n = len(history)

    if n == 0:
        prediction = 0.0
    else:
        last_obs_date = history["date"].iloc[-1]
        last_obs_admissions = float(history["admissions"].iloc[-1])
        gap_days = (target_end_date - last_obs_date).days

        # Find annual analogue: closest row to target_end_date - 364 days
        target_last_year = target_end_date - pd.Timedelta(days=364)
        diffs = (history["date"] - target_last_year).abs()
        idx = diffs.idxmin()
        min_diff_days = diffs.loc[idx].days

        if min_diff_days <= 28:
            analogue_admissions = float(history["admissions"].iloc[idx])
            has_analogue = True
        else:
            has_analogue = False

        if gap_days <= 28:
            # Short-lag branch: trend extrapolation with seasonal anchor
            k = min(3, n)
            if k >= 3:
                recent = history.iloc[-k:]
                y = recent["admissions"].values.astype(float)
                x = np.arange(k, dtype=float)
                # OLS: y = intercept + slope * x
                slope, intercept = np.polyfit(x, y, 1)
                first_of_k_date = recent["date"].iloc[0]
                x_target = (target_end_date - first_of_k_date).days / 7.0
                trend_pred = intercept + slope * x_target

                # If slope is negative, fall back to last observation
                if slope < 0:
                    trend_pred = last_obs_admissions
            else:
                # n < 3: use last_obs as persistence component
                trend_pred = last_obs_admissions

            if has_analogue:
                w_persist = 0.5 + 0.01 * (28 - gap_days)
                prediction = (
                    w_persist * trend_pred
                    + (1 - w_persist) * analogue_admissions
                )
            else:
                prediction = trend_pred
        else:
            # Long-lag branch: pure annual analogue
            if has_analogue:
                prediction = analogue_admissions
            else:
                prediction = 0.0

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```