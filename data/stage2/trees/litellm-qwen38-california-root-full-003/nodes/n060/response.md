

```python
"""
Stability-weighted undamped trend-seasonal blend (n029-d000).

Mechanism:
- Short-lag branch (lag <= 28 days, >= 3 rows):
  1. Fit OLS y = a + b*x on last n = min(6, len) rows, x = 0..n-1.
  2. Undamped multi-step trend: steps = 0 if lag==0 else max(1, round(lag/7));
     trend = a + b*(n-1+steps).
  3. Seasonal anchor: row closest to target_end_date - 364 within 14 days;
     fallback to median of rows within 180 days of target-364; else overall median.
  4. Stability weight: R2 from OLS fit; w = 0.30 + 0.60*clip(R2,0,1);
     if steps >= 2, w *= 0.95.
  5. prediction = w*trend + (1-w)*seasonal.
  6. If trend nonfinite or negative, fall back to seasonal (or mean).

- Long-lag branch (lag > 28):
  Seasonal anchor with same 3-level fallback.

- len < 3: seasonal anchor or overall mean.
- Empty history: 0.
- Final value clipped to finite nonnegative.

Deviation from parent: removes damping (phi=0.85) and replaces fixed 0.5/0.5
blend with R2-based stability weighting that gives more weight to the undamped
trend when local fit is good, reducing overshoot/undershoot bias.
"""

import json
import os
import numpy as np
import pandas as pd
from datetime import timedelta


def get_seasonal_anchor(df, target_end_date):
    """3-level seasonal fallback:
    1. Row closest to target-364 within 14 days.
    2. Median of rows within 180 days of target-364.
    3. Overall median.
    Returns float or None if df is empty.
    """
    if len(df) == 0:
        return None

    target_minus_364 = target_end_date - timedelta(days=364)
    date_diff = (df["date"] - target_minus_364).dt.days.abs()

    # Level 1: closest within 14 days
    closest_idx = date_diff.idxmin()
    closest_diff = int(date_diff.loc[closest_idx])
    if closest_diff <= 14:
        return float(df.loc[closest_idx, "admissions"])

    # Level 2: median of rows within 180 days of target-364
    mask_180 = date_diff <= 180
    if mask_180.sum() > 0:
        return float(df.loc[mask_180, "admissions"].median())

    # Level 3: overall median
    return float(df["admissions"].median())


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        lag = (target_end_date - last_obs_date).days

        if lag <= 28 and len(df) >= 3:
            # Short-lag: undamped OLS trend + seasonal, stability-weighted
            n = min(6, len(df))
            recent = df.iloc[-n:]
            y = recent["admissions"].values.astype(float)
            x = np.arange(n, dtype=float)

            # OLS fit: y = intercept + slope * x
            slope, intercept = np.polyfit(x, y, 1)

            # Undamped multi-step horizon
            if lag == 0:
                steps = 0
            else:
                steps = max(1, int(round(lag / 7)))

            trend = intercept + slope * (n - 1 + steps)

            # Seasonal anchor
            seasonal = get_seasonal_anchor(df, target_end_date)

            # Compute R2
            y_hat = intercept + slope * x
            ss_res = float(np.sum((y - y_hat) ** 2))
            ss_tot = float(np.sum((y - np.mean(y)) ** 2))

            if ss_tot < 1e-8:
                r2 = 1.0 if ss_res < 1e-8 else 0.5
            else:
                r2 = 1.0 - ss_res / ss_tot

            # Stability weight
            w = 0.30 + 0.60 * np.clip(r2, 0.0, 1.0)
            if steps >= 2:
                w *= 0.95

            # Combine
            if seasonal is not None and np.isfinite(seasonal):
                prediction = w * trend + (1.0 - w) * seasonal
            else:
                prediction = trend

            # Fallback if trend is nonfinite or negative
            if not np.isfinite(prediction) or prediction < 0:
                if seasonal is not None and np.isfinite(seasonal):
                    prediction = seasonal
                else:
                    prediction = float(df["admissions"].mean())

        elif lag <= 28 and len(df) < 3:
            # Fewer than 3 rows: seasonal or overall mean
            seasonal = get_seasonal_anchor(df, target_end_date)
            if seasonal is not None and np.isfinite(seasonal):
                prediction = seasonal
            else:
                prediction = float(df["admissions"].mean())

        else:
            # Long-lag: seasonal anchor with same fallbacks
            seasonal = get_seasonal_anchor(df, target_end_date)
            if seasonal is not None and np.isfinite(seasonal):
                prediction = seasonal
            else:
                prediction = float(df["admissions"].mean())

    # Enforce nonnegative and finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```