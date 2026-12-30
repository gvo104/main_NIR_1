

```python
"""
Ratio-adjusted seasonal forecast for weekly Texas influenza hospital admissions.

Mechanism:
- Short-lag (target within 28 days of last observation): Fit a least-squares
  linear trend to the last 6 weekly observations and extrapolate to the target
  week using the calendar-aligned horizon.
- Long-lag (target more than 28 days beyond last observation): Use a ratio-
  adjusted seasonal forecast. The prior-year target-period value is adjusted
  by the ratio of the most recent observation to its own prior-year equivalent,
  capturing inter-annual level shifts. This is particularly beneficial for
  long-lag origins (161-203 days ahead) where the current season may deviate
  significantly from the prior year.

Fallbacks:
- If prior_last_val is 0 or not found within 14 days: use prior_target_val directly.
- If prior_target_val not found within 14 days: use median of last min(12, n) observations.

Control check (n007):
- last_date=2024-04-27, last_val=150, target_end_date=2024-11-16, lag=203d
- prior_year_last = 2024-04-27 - 365d = 2023-04-28; closest obs 2023-04-29 (1d) → 110
- prior_year_target = 2024-11-16 - 365d = 2023-11-17; closest obs 2023-11-18 (1d) → 373
- ratio = 150/110 ≈ 1.3636; forecast = 1.3636 * 373 ≈ 508.6
"""

import json
import os

import numpy as np
import pandas as pd


def find_closest_obs(df, target_date, max_days=14):
    """Find the closest observation to target_date within max_days.
    Returns the admissions value (float) or None if no observation within range."""
    date_diffs = (df["date"] - target_date).abs()
    min_diff_idx = date_diffs.idxmin()
    min_diff_days = int(date_diffs.loc[min_diff_idx].days)
    if min_diff_days <= max_days:
        return float(df["admissions"].loc[min_diff_idx])
    return None


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read and prepare history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Only use observations up to target_end_date
    df = df[df["date"] <= target_end_date].reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_val = float(df["admissions"].iloc[-1])
        target_lag_days = (target_end_date - last_date).days

        if n >= 6 and target_lag_days <= 28:
            # Short-lag: 6-week linear trend extrapolation
            last6 = df["admissions"].iloc[-6:].values.astype(float)
            t = np.arange(6, dtype=float)

            t_mean = t.mean()
            y_mean = last6.mean()
            ss_tt = np.sum((t - t_mean) ** 2)
            ss_ty = np.sum((t - t_mean) * (last6 - y_mean))

            if ss_tt == 0:
                prediction = max(0.0, float(y_mean))
            else:
                b = ss_ty / ss_tt
                a = y_mean - b * t_mean

                h = max(1, round(target_lag_days / 7))
                forecast = a + b * (5 + h)

                if not np.isfinite(forecast) or forecast < 0:
                    last_fit = a + b * 5
                    forecast = max(0.0, last_fit)

                prediction = max(0.0, float(forecast))
        else:
            # Long-lag or insufficient data: ratio-adjusted seasonal forecast
            # Step 1: Find prior-year target value
            prior_year_target = target_end_date - pd.Timedelta(days=365)
            prior_target_val = find_closest_obs(df, prior_year_target, max_days=14)

            # Step 2: Find prior-year last observation value
            prior_year_last = last_date - pd.Timedelta(days=365)
            prior_last_val = find_closest_obs(df, prior_year_last, max_days=14)

            # Step 3: Apply ratio adjustment or fallbacks
            if prior_target_val is not None:
                if prior_last_val is not None and prior_last_val > 0:
                    ratio = last_val / prior_last_val
                    prediction = ratio * prior_target_val
                else:
                    # Fallback A: prior_last_val is 0 or not found
                    prediction = prior_target_val
            else:
                # Fallback B: prior_target_val not found within 14 days
                k = min(12, n)
                prediction = float(df["admissions"].iloc[-k:].median())

    # Final safety: ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```