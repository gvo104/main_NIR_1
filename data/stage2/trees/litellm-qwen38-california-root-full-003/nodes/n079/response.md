

```python
"""
Long-lag seasonal anchor with YoY level scaling for weekly California influenza
hospital admissions.

Mechanism:
- Compute target_lag_days = (target_end_date - last_observed_date).days
- If target_lag_days <= 28: forecast = y[-1] (persistence, unchanged from parent).
- If target_lag_days > 28:
  1. Anchor: closest row to target_end_date - 364 days. If within 14 days, use
     that row's value. Otherwise, use mean of same calendar month in prior year.
     If no such rows, use overall mean. If no rows at all, use 0.
  2. Ratio: Compute mean of "current window" (rows in (last_date - 91d, last_date])
     and "prior window" (rows in (last_date - 364d - 91d, last_date - 364d]).
     ratio = mean(current) / mean(prior) if both nonempty and prior mean > 1e-9,
     else ratio = 1. Clip ratio to [0.25, 4.0].
  3. prediction = anchor * ratio. If nonfinite, use anchor. If anchor nonfinite,
     use overall mean. Clip to >= 0.

Rationale: For 161-203-day-lag origins, the last data are from spring while the
target is late fall. The unadjusted seasonal naive (parent) uses the prior-year
same-week value directly, ignoring that current-year severity may differ from
last year. By scaling the anchor by a recent-year/spring prior-year level ratio,
we capture year-over-year severity shifts. If levels match, the ratio is ~1 and
it reduces to the parent's seasonal naive.

Control check (long_lag case):
- target_end_date = 2024-11-16, last_date = 2024-04-27, lag = 203 days
- target_minus_52w = 2023-11-18, anchor = 360 (exact match, 0 days away)
- Current window: (2024-01-26, 2024-04-27] captures spring 2024 data
- Prior window: (2023-01-27, 2023-04-28] captures spring 2023 data
- Ratio = mean(current)/mean(prior), clipped to [0.25, 4.0]
- Prediction = 360 * ratio (finite, nonnegative, scaled forecast)
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    dates = pd.DatetimeIndex(df["date"].values)
    y = df["admissions"].values.astype(float)
    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_observed_date = dates[-1]
        target_lag_days = (target_end_date - last_observed_date).days

        if target_lag_days <= 28:
            # Short lag: persistence (last observation)
            prediction = float(y[-1])
        else:
            # Long lag: seasonal anchor with YoY level scaling

            # Step 1: Determine anchor (closest to target_end_date - 364 days)
            target_minus_52w = target_end_date - pd.Timedelta(days=364)
            date_diffs = np.abs((dates - target_minus_52w).days).values
            idx = int(np.argmin(date_diffs))

            if date_diffs[idx] <= 14:
                anchor = float(y[idx])
            else:
                # Fallback: mean of same calendar month in prior year
                target_month = target_end_date.month
                target_year = target_end_date.year
                mask = (df["date"].dt.month == target_month) & (
                    df["date"].dt.year == target_year - 1
                )
                if mask.any():
                    anchor = float(y[mask.values].mean())
                else:
                    anchor = float(np.mean(y))

            # Step 2: Compute YoY level ratio
            last_date = last_observed_date
            prior_center = last_date - pd.Timedelta(days=364)

            # Current window: rows > last_date - 91 days and <= last_date
            current_mask = (dates > last_date - pd.Timedelta(days=91)) & (
                dates <= last_date
            )
            # Prior window: rows > (last_date - 364 days) - 91 days and <= (last_date - 364 days)
            prior_mask = (dates > prior_center - pd.Timedelta(days=91)) & (
                dates <= prior_center
            )

            if current_mask.any() and prior_mask.any():
                current_mean = float(y[current_mask].mean())
                prior_mean = float(y[prior_mask].mean())
                if prior_mean > 1e-9:
                    ratio = current_mean / prior_mean
                    ratio = float(np.clip(ratio, 0.25, 4.0))
                else:
                    ratio = 1.0
            else:
                ratio = 1.0

            # Step 3: Compute prediction
            prediction = anchor * ratio

            # Safety: if nonfinite, fall back to anchor, then overall mean
            if not np.isfinite(prediction):
                prediction = anchor
            if not np.isfinite(prediction):
                prediction = float(np.mean(y))

    # Clip to nonnegative
    prediction = max(0.0, prediction)

    # Final safety: ensure finite
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```