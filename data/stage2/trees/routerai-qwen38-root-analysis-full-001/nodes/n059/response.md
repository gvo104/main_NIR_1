```python
#!/usr/bin/env python3
"""
Long-lag level-shift adjusted annual analogue.

Mechanism:
- For short-lag origins (target_lag_days <= 14 and n_rows >= 4): Use linear trend
  extrapolation from the last 6 observations (same as parent).
- For long-lag origins (target_lag_days > 14) with sufficient history (n_rows >= 55):
  1. Compute d_t = target_end_date - 364 days. Find A_t as the nearest history
     row to d_t within 7 days.
  2. Compute d_l = last_date - 364 days. Find A_l as the nearest history row
     to d_l within 7 days.
  3. If both A_t and A_l are available:
     full_shift = last_val + (A_t - A_l)
     prediction = max(0, 0.5 * A_t + 0.5 * full_shift)
     which is equivalently A_t + 0.5 * (last_val - A_l).
  4. If A_l is missing or > 7 days away, prediction = A_t (reduces to parent).
  5. If A_t is missing or > 7 days away, fall back to median of all admissions.
- Fallbacks: n_rows < 4 -> last value; 4 <= n_rows < 55 with long lag -> median.

Rationale: When the current season's latest available level differs from the
prior-year same-week level, the unscaled prior-year target (A_t) can be biased.
The level-shifted analogue (full_shift) captures the inter-seasonal level
difference. Averaging the two hedges against cases where the level difference
does not persist to the target week, while still capturing the shift when it does.
When current and prior-year levels agree (last_val ≈ A_l), the prediction reduces
to A_t, matching the parent behavior.

No ratios are used, so there are no zero-denominator issues.
"""

import json
import os

import numpy as np
import pandas as pd


def find_nearest_within(df_dates, target_date, max_days=7):
    """Find the index of the date in df_dates closest to target_date within max_days.
    Returns (index, value) or (None, None) if no match within max_days."""
    diffs = (df_dates - target_date).abs()
    idx = diffs.idxmin()
    min_diff = diffs.min()
    if min_diff <= pd.Timedelta(days=max_days):
        return idx
    return None


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    if n_rows == 0:
        prediction = 0.0
    elif n_rows < 4:
        prediction = float(df["admissions"].iloc[-1])
    else:
        last_date = df["date"].iloc[-1]
        last_val = float(df["admissions"].iloc[-1])
        target_lag_days = (target_end_date - last_date).days

        if target_lag_days <= 14:
            # Short-lag: linear trend extrapolation
            n_window = min(6, n_rows)
            window = df.tail(n_window)
            y = window["admissions"].values.astype(float)
            x = np.arange(n_window, dtype=float)

            coeffs = np.polyfit(x, y, 1)
            b = coeffs[0]
            a = coeffs[1]

            if b < 0:
                prediction = float(y[-1])
            else:
                x_target = (n_window - 1) + round(target_lag_days / 7)
                prediction = a + b * x_target
                if prediction < 0:
                    prediction = 0.0
        elif n_rows < 55:
            # Long-lag but insufficient history for annual analogue
            prediction = float(df["admissions"].median())
        else:
            # Long-lag with sufficient history: level-shift adjusted annual analogue
            median_fallback = float(df["admissions"].median())

            # Step 1: Find A_t (prior-year analogue for target)
            d_t = target_end_date - pd.Timedelta(days=364)
            idx_a_t = find_nearest_within(df["date"], d_t, max_days=7)

            if idx_a_t is None:
                # A_t not available, fall back to median
                prediction = median_fallback
            else:
                A_t = float(df["admissions"].iloc[idx_a_t])

                # Step 2: Find A_l (prior-year analogue for last observation)
                d_l = last_date - pd.Timedelta(days=364)
                idx_a_l = find_nearest_within(df["date"], d_l, max_days=7)

                if idx_a_l is not None and np.isfinite(last_val) and np.isfinite(A_t):
                    A_l = float(df["admissions"].iloc[idx_a_l])
                    # Level-shift adjusted prediction
                    full_shift = last_val + (A_t - A_l)
                    prediction = max(0.0, 0.5 * A_t + 0.5 * full_shift)
                else:
                    # A_l missing or nonfinite: use unscaled A_t (parent behavior)
                    prediction = A_t

    # Ensure finite and nonnegative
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