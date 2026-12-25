

```python
#!/usr/bin/env python3
"""
Linear trend projection for short lag in weekly NY influenza hospital admissions forecasting.

Mechanism:
- Compute gap_days = (target_end_date - last_date).days
- If gap_days <= 21 (short lag):
  - Take the last min(5, len(df)) rows
  - If fewer than 3 rows or all values are 0, use last_obs as level (fallback)
  - Otherwise, fit a linear regression with x = day offsets from the first selected row
    and y = admissions. Project to x = (target_end_date - first_selected_date).days
  - Clip projection to nonnegative
  - Find seasonal_analogue_target (closest to target_end_date - 364d within 21 days)
  - If seasonal_analogue_target is None: forecast = projection
  - Else: forecast = 0.5 * projection + 0.5 * seasonal_analogue_target
- If 22 <= gap_days <= 60 (medium lag):
  - forecast = 0.5 * mean(last 3) + 0.5 * seasonal_analogue_target (or mean(last 3) if None)
- If gap_days > 60 (long lag):
  - forecast = 0.9 * seasonal_analogue_target + 0.1 * mean(last 3) (or mean(last 3) if None)
- Clip to nonnegative, NaN to 0.
- Fallback: if history is empty, write 0.0.

Rationale: When the epidemic is accelerating (common in early flu season), a linear trend
fitted to recent observations projects above the last observation, capturing expected growth
over the gap. This reduces under-forecasting on short-lag origins during rising phases.
The 50/50 blend with the seasonal analogue balances the trend projection with prior-year
information.
"""

import json
import os
import pandas as pd
import numpy as np


def find_closest(df, target_date, max_days=21):
    """Find the row in df closest to target_date within max_days. Ties -> earlier date."""
    diffs = (df["date"] - target_date).abs()
    min_diff = diffs.min()
    if min_diff > pd.Timedelta(days=max_days):
        return None
    candidates = df[diffs <= pd.Timedelta(days=max_days)]
    cand_diffs = (candidates["date"] - target_date).abs()
    min_cand_diff = cand_diffs.min()
    tied = candidates[cand_diffs == min_cand_diff]
    earliest_idx = tied["date"].idxmin()
    return float(df.loc[earliest_idx, "admissions"])


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    last_date = df["date"].iloc[-1]
    gap_days = (target_end_date - last_date).days

    # Find seasonal analogue target: closest to (target_end_date - 364d) within 21 days
    analogue_date = target_end_date - pd.Timedelta(days=364)
    seasonal_analogue_target = find_closest(df, analogue_date, max_days=21)

    # Branch based on gap_days
    if gap_days <= 21:
        n_recent = min(5, len(df))
        recent = df.iloc[-n_recent:]
        recent_vals = recent["admissions"].values.astype(float)

        if n_recent < 3 or np.all(recent_vals == 0):
            # Fallback: use last observation as level
            projection = float(recent_vals[-1])
        else:
            # Fit linear regression: x = day offsets from first selected row
            first_date = recent["date"].iloc[0]
            x = ((recent["date"] - first_date).dt.days).values.astype(float)
            y = recent_vals

            x_mean = x.mean()
            y_mean = y.mean()
            Sxx = np.sum((x - x_mean) ** 2)
            Sxy = np.sum((x - x_mean) * (y - y_mean))

            if Sxx == 0:
                projection = y_mean
            else:
                slope = Sxy / Sxx
                intercept = y_mean - slope * x_mean
                # Project to days from first selected row to target_end_date
                x_target = (target_end_date - first_date).days
                projection = intercept + slope * x_target

            # Clip to nonnegative
            projection = max(0.0, projection)

        if seasonal_analogue_target is None:
            forecast = projection
        else:
            forecast = 0.5 * projection + 0.5 * seasonal_analogue_target
    elif gap_days <= 60:
        n = min(3, len(df))
        recent_mean = float(df["admissions"].iloc[-n:].mean())
        if seasonal_analogue_target is not None:
            forecast = 0.5 * recent_mean + 0.5 * seasonal_analogue_target
        else:
            forecast = recent_mean
    else:
        n = min(3, len(df))
        recent_mean = float(df["admissions"].iloc[-n:].mean())
        if seasonal_analogue_target is not None:
            forecast = 0.9 * seasonal_analogue_target + 0.1 * recent_mean
        else:
            forecast = recent_mean

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(forecast)}, f)


if __name__ == "__main__":
    main()
```