

```python
"""
Short-lag seasonal-persistence blend for weekly California influenza
hospital admissions.

Mechanism:
- Compute target_lag_days = (target_end_date - last_observed_date).days
- If target_lag_days <= 28 (short lag):
  - recent = admissions on last_observed_date
  - anchor = target_end_date - 364 days
  - Find the history row with smallest |date - anchor| among rows with
    |date - anchor| <= 14. Ties choose earliest date.
  - If none within 14 days, try |date - anchor| <= 28.
  - If still none, seasonal = recent.
  - prediction = 0.5 * recent + 0.5 * seasonal
- If target_lag_days > 28 (long lag):
  - Multi-year seasonal average: for k = 1..9, collect rows within 14 days
    of target_end_date - 364*k. Stop when anchor + 14 days < first date.
  - Prediction = mean of collected values.
  - Fallback to overall mean if none found.

Fallbacks:
- If history is empty, write 0.
- If prediction is nonfinite or negative, replace with recent (short) or
  overall mean (long).
- Clip to 0.

Deviation from parent: Replaces the parent's 8-week linear trend
extrapolation for short-lag origins with a 50/50 blend of the current level
and the nearest prior-year same-season value. This anchors the one-week-ahead
forecast to the actual calendar season and avoids extrapolating a noisy
recent slope, which is expected to reduce MAE when the recent trend is
volatile or the season is turning.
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

    n = len(df)
    if n == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    dates = pd.DatetimeIndex(df["date"].values)
    y = df["admissions"].values.astype(float)

    last_observed_date = dates[-1]
    target_lag_days = (target_end_date - last_observed_date).days

    if target_lag_days <= 28:
        # Short lag: seasonal-persistence blend
        recent = float(y[-1])
        anchor = target_end_date - pd.Timedelta(days=364)

        # Find nearest prior-year row within 14 days of anchor
        date_diffs = np.abs((dates - anchor).days).values

        # First try within 14 days
        mask_14 = date_diffs <= 14
        if mask_14.any():
            matching_indices = np.where(mask_14)[0]
            min_diff = date_diffs[matching_indices].min()
            candidates = matching_indices[date_diffs[matching_indices] == min_diff]
            best_idx = candidates[np.argmin(dates[candidates])]
            seasonal = float(y[best_idx])
        else:
            # Try within 28 days
            mask_28 = date_diffs <= 28
            if mask_28.any():
                matching_indices = np.where(mask_28)[0]
                min_diff = date_diffs[matching_indices].min()
                candidates = matching_indices[date_diffs[matching_indices] == min_diff]
                best_idx = candidates[np.argmin(dates[candidates])]
                seasonal = float(y[best_idx])
            else:
                seasonal = recent

        prediction = 0.5 * recent + 0.5 * seasonal
    else:
        # Long lag: multi-year seasonal average
        collected_values = []
        first_date = dates[0]

        for k in range(1, 10):
            anchor_date = target_end_date - pd.Timedelta(days=364 * k)

            # Stop if even the latest possible matching date is before
            # the first observation — no further k will yield matches
            if anchor_date + pd.Timedelta(days=14) < first_date:
                break

            date_diffs = np.abs((dates - anchor_date).days).values
            mask = date_diffs <= 14
            if mask.any():
                collected_values.extend(y[mask].tolist())

        if collected_values:
            prediction = float(np.mean(collected_values))
        else:
            prediction = float(np.mean(y))

    # Safety checks
    if not np.isfinite(prediction) or prediction < 0:
        if target_lag_days <= 28:
            prediction = float(y[-1])
        else:
            prediction = float(np.mean(y))
        if not np.isfinite(prediction) or prediction < 0:
            prediction = 0.0

    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```