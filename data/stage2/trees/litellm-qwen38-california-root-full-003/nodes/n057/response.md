

```python
"""
Seasonal Ratio Method for Short-Lag Origins

Mechanism:
- Short-lag (target_lag_days <= 28) with sufficient history (len >= 53):
  1. Compute seasonal_anchor = admissions at the row closest to (target_end_date - 364 days).
  2. For each of the last 4 observations at date d_i, find the row closest to (d_i - 364 days);
     compute ratio_i = admissions(d_i) / admissions(d_i - 364 days) where denominator > 0.
  3. If at least 2 valid ratios exist: prediction = seasonal_anchor * mean(valid_ratios).
  4. If fewer than 2 valid ratios: fall back to linear trend (last 6 obs, OLS, extrapolate
     steps = max(1, target_lag_days // 7) beyond the last observed point).
- Long-lag (target_lag_days > 28) or insufficient history (len < 53):
  Use the parent's seasonal window average (±7 days around anchor, then ±14 days,
  then closest single point, then overall mean).

Applicability:
- The seasonal ratio captures both the seasonal position (via the anchor from the
  same period last year) and the year-over-year level shift (via the mean of recent
  YoY ratios). This is particularly effective when the target falls in a seasonally
  distinct period (e.g., peak flu season) where linear trend extrapolation from
  recent off-season data would severely underpredict.

Deviation from planner direction: None for the short-lag mechanism. For the long-lag
case, the parent's window average is retained as it provides a more robust estimate
than a single point and handles edge cases with small calendar gaps.
"""

import json
import os
import numpy as np
import pandas as pd
from datetime import timedelta


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    last_obs_date = df["date"].iloc[-1]
    target_lag_days = (target_end_date - last_obs_date).days

    if target_lag_days <= 28 and len(df) >= 53:
        # === Seasonal ratio method for short-lag ===

        # Step 1: Find seasonal anchor (closest row to target_end_date - 364 days)
        anchor_date = target_end_date - timedelta(days=364)
        anchor_idx = (df["date"] - anchor_date).abs().idxmin()
        seasonal_anchor = float(df.loc[anchor_idx, "admissions"])

        # Step 2: Compute YoY ratios for the last 4 observations
        last_4 = df.iloc[-4:]
        valid_ratios = []

        for i in range(len(last_4)):
            d_i = last_4["date"].iloc[i]
            adm_i = float(last_4["admissions"].iloc[i])
            target_prev = d_i - timedelta(days=364)
            prev_idx = (df["date"] - target_prev).abs().idxmin()
            prev_val = float(df.loc[prev_idx, "admissions"])

            if prev_val > 0:
                ratio = adm_i / prev_val
                valid_ratios.append(ratio)

        # Step 3: If at least 2 valid ratios, use seasonal ratio prediction
        if len(valid_ratios) >= 2:
            prediction = seasonal_anchor * np.mean(valid_ratios)
        else:
            # Step 4: Fall back to linear trend
            n = min(6, len(df))
            recent = df.iloc[-n:]
            y = recent["admissions"].values.astype(float)
            x = np.arange(n, dtype=float)
            slope, intercept = np.polyfit(x, y, 1)
            steps = max(1, target_lag_days // 7)
            predict_x = n + (steps - 1)
            prediction = intercept + slope * predict_x

    else:
        # === Long-lag or insufficient data: seasonal window average ===
        if len(df) >= 3:
            anchor_date = target_end_date - timedelta(days=364)
            date_diff = (df["date"] - anchor_date).dt.days.abs()

            # Try ±7 days window
            mask_7 = date_diff <= 7
            if mask_7.sum() >= 1:
                prediction = float(df.loc[mask_7, "admissions"].mean())
            else:
                # Expand to ±14 days
                mask_14 = date_diff <= 14
                if mask_14.sum() >= 1:
                    prediction = float(df.loc[mask_14, "admissions"].mean())
                else:
                    # Fallback: closest single point
                    closest_idx = date_diff.idxmin()
                    prediction = float(df.loc[closest_idx, "admissions"])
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