

```python
"""
Trend-blended seasonal ratio forecast for weekly NY influenza admissions.

Mechanism:
  - If gap_days <= 28 (short-lag branch):
    1. Compute seasonal_ratio_pred: find observation closest to target_end_date - 364 days
       (seasonal_val), find observation closest to last_date - 364 days (recent_last_year),
       prediction = seasonal_val * last_val / recent_last_year (persistence fallback if
       recent_last_year == 0).
    2. Compute trend_pred: fit OLS linear regression on the last min(6, n) observations
       (admissions vs. 0-based week index), extrapolate to index = (k-1) + gap_days/7.
       Clamp to max(0, trend_pred).
    3. prediction = 0.5 * seasonal_ratio_pred + 0.5 * trend_pred.
    4. If fewer than 3 observations available, skip trend and use seasonal_ratio_pred alone.
  - If gap_days > 28 (long-lag branch): seasonal naive (value closest to target_end_date - 364 days).
  - Final clamp: max(0, prediction).

Applicability:
  - Short gaps: The seasonal ratio captures proportional year-over-year shape, while the
    linear trend captures recent momentum (acceleration/deceleration) that the ratio alone
    discards. The 50/50 blend is conservative and avoids overreacting to noisy short trends.
  - Long gaps: The last observation is from a different seasonal phase, so we anchor to
    the same calendar period last year (seasonal naive).

Deviation from plan: None. The implementation follows the direction exactly.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    last_date = df["date"].iloc[-1]
    last_val = float(df["admissions"].iloc[-1])

    gap_days = (target_end_date - last_date).days

    if gap_days <= 28:
        # --- Seasonal ratio component ---
        target_last_year = target_end_date - pd.Timedelta(days=364)
        diffs_seasonal = (df["date"] - target_last_year).abs()
        idx_seasonal = diffs_seasonal.idxmin()
        seasonal_val = float(df["admissions"].iloc[idx_seasonal])

        last_obs_last_year = last_date - pd.Timedelta(days=364)
        diffs_recent = (df["date"] - last_obs_last_year).abs()
        idx_recent = diffs_recent.idxmin()
        recent_last_year = float(df["admissions"].iloc[idx_recent])

        if recent_last_year > 0:
            ratio = last_val / recent_last_year
            seasonal_ratio_pred = seasonal_val * ratio
        else:
            seasonal_ratio_pred = last_val

        # --- Trend component ---
        n = len(df)
        if n >= 3:
            k = min(6, n)
            recent = df["admissions"].iloc[-k:].values.astype(float)
            x = np.arange(k, dtype=float)

            x_mean = x.mean()
            y_mean = recent.mean()
            Sxx = np.sum((x - x_mean) ** 2)
            Sxy = np.sum((x - x_mean) * (recent - y_mean))

            if Sxx > 0:
                slope = Sxy / Sxx
                intercept = y_mean - slope * x_mean
                target_idx = (k - 1) + gap_days / 7.0
                trend_pred = intercept + slope * target_idx
            else:
                trend_pred = recent[-1]

            trend_pred = max(0.0, trend_pred)
            prediction = 0.5 * seasonal_ratio_pred + 0.5 * trend_pred
        else:
            # Fallback: fewer than 3 observations, use seasonal ratio alone
            prediction = seasonal_ratio_pred
    else:
        # --- Long-lag branch: seasonal naive ---
        target_last_year = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - target_last_year).abs()
        idx = diffs.idxmin()
        prediction = float(df["admissions"].iloc[idx])

    prediction = max(0.0, prediction)

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```