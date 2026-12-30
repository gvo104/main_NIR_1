

```python
"""
YoY Ratio Momentum Adjustment for Short-Lag Origins (direction n041-d001).

Mechanism:
  1. Read task.json for target_end_date; read history.csv sorted by date.
  2. Compute last_observed_date, last_observed_value; second_last_date, second_last_value.
  3. Compute target_last_year = target_end_date - 364 days; find seasonal_target (±7-day match).
  4. Compute recent_last_year = last_observed_date - 364 days; find seasonal_recent (±7-day match).
  5. Compute prev_last_year = second_last_date - 364 days; find seasonal_prev (±7-day match).
  6. If target_lag_days <= 42 AND seasonal_recent > 0 AND seasonal_prev > 0 AND seasonal_target is not None:
       current_ratio = last_obs / seasonal_recent
       prev_ratio = second_last_value / seasonal_prev
       If prev_ratio > 0:
           momentum = (current_ratio / prev_ratio) ** 0.5
           forecast = seasonal_target * current_ratio * momentum
       Else:
           forecast = last_obs * (seasonal_target / seasonal_recent)  [parent behavior]
  7. Elif target_lag_days <= 42 AND seasonal_recent > 0 AND seasonal_target is not None:
       forecast = last_obs * (seasonal_target / seasonal_recent)  [parent behavior]
  8. Elif seasonal_target is not None: forecast = seasonal_target.
  9. Else: forecast = last_observed_value.
  10. If history has fewer than 2 rows, use last_obs or 0. Clamp to max(0, forecast), ensure finite.

Rationale:
  The parent uses a single-point ratio (last_obs/seasonal_recent) assuming the proportionality
  constant is stable. During the influenza growth phase (autumn onset), the week-over-week
  change in the year-over-year ratio indicates whether the current season is accelerating or
  decelerating relative to last year. The square-root momentum factor dampens the adjustment
  to avoid over-correction while still capturing the trend in the ratio.

Control input trace:
  target_end_date = 2024-11-23
  last_observed_date = 2024-11-09, last_observed_value = 182
  second_last_date = 2024-11-02, second_last_value = 95
  target_last_year = 2023-11-25 → seasonal_target = 534
  recent_last_year = 2023-11-11 → seasonal_recent = 427
  prev_last_year = 2023-11-04 → seasonal_prev = (some value from history, season still building)
  current_ratio = 182/427 ≈ 0.426
  prev_ratio = 95/seasonal_prev (lower than current_ratio since season was still building)
  momentum = (current_ratio / prev_ratio) ** 0.5 > 1
  forecast = 534 * 0.426 * momentum > 227.6 (parent's value)
"""

import json
import math
import os

import pandas as pd


def find_closest_value(df, target_date, max_days=7):
    """Find the admissions value for target_date (exact match or closest within ±max_days).

    Returns None if no row is within the tolerance.
    """
    mask_exact = df["date"] == target_date
    if mask_exact.any():
        return float(df.loc[mask_exact, "admissions"].iloc[0])

    diff = (df["date"] - target_date).abs()
    mask_close = diff <= pd.Timedelta(days=max_days)
    if mask_close.any():
        idx_close = diff[mask_close].idxmin()
        return float(df.loc[idx_close, "admissions"])

    return None


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    elif n == 1:
        prediction = float(df.iloc[-1]["admissions"])
    else:
        last_observed_date = df.iloc[-1]["date"]
        last_observed_value = float(df.iloc[-1]["admissions"])
        second_last_date = df.iloc[-2]["date"]
        second_last_value = float(df.iloc[-2]["admissions"])

        target_last_year = target_end_date - pd.Timedelta(days=364)
        seasonal_target = find_closest_value(df, target_last_year)

        recent_last_year = last_observed_date - pd.Timedelta(days=364)
        seasonal_recent = find_closest_value(df, recent_last_year)

        prev_last_year = second_last_date - pd.Timedelta(days=364)
        seasonal_prev = find_closest_value(df, prev_last_year)

        target_lag_days = (target_end_date - last_observed_date).days

        if (
            target_lag_days <= 42
            and seasonal_recent is not None
            and seasonal_prev is not None
            and seasonal_target is not None
            and seasonal_recent > 0
            and seasonal_prev > 0
        ):
            current_ratio = last_observed_value / seasonal_recent
            prev_ratio = second_last_value / seasonal_prev
            if prev_ratio > 0:
                momentum = (current_ratio / prev_ratio) ** 0.5
                prediction = seasonal_target * current_ratio * momentum
            else:
                # prev_ratio == 0 (second_last_value was 0), fall back to parent
                prediction = last_observed_value * (seasonal_target / seasonal_recent)
        elif (
            target_lag_days <= 42
            and seasonal_recent is not None
            and seasonal_target is not None
            and seasonal_recent > 0
        ):
            # Parent behavior: multiplicative seasonal ratio
            prediction = last_observed_value * (seasonal_target / seasonal_recent)
        elif seasonal_target is not None:
            # Seasonal naive fallback
            prediction = seasonal_target
        else:
            # Last resort
            prediction = last_observed_value

    if not math.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```