

```python
#!/usr/bin/env python3
"""
Most-Recent Long-Lag Seasonal Analogue for weekly NY influenza hospital admissions.

Mechanism:
- Computes gap_days = (target_end_date - last_observed_date).days.
- Short lag (gap <= 21 days): Multi-week level ratio (preserved from parent).
  a) Compute seasonal_target_date = target_end_date - 364 days. Find seasonal_target_value via nearest observation within 14-day tolerance.
  b) For each of the last K=4 weeks in the history (most recent first), compute last_year_date = this_week_date - 364 days. Find the nearest observation to last_year_date within 14-day tolerance. If both this_week_value and last_year_value exist and last_year_value > 0, record ratio_i = this_week_value / last_year_value.
  c) If at least 2 valid ratios are found and seasonal_target_value is available: forecast = seasonal_target_value * median(ratios).
  d) If fewer than 2 valid ratios but seasonal_target_value and seasonal_last_value (at last_obs_date - 364) are available and seasonal_last_value > 0: fall back to single-point ratio: forecast = last_obs * (seasonal_target_value / seasonal_last_value).
  e) If no seasonal data at all: forecast = last_obs.
- Medium lag (22-60 days): Mean of last 3 * seasonal ratio (preserved from parent).
- Long lag (> 60 days): Most-Recent Long-Lag Seasonal Analogue (NEW).
  For target_end_date, examine offsets 364, 728, and 1092 days earlier in that order.
  For each offset, find the nearest history observation within 14 days, with ties resolved by earliest date.
  Use the first found value as the forecast.
  If no seasonal analogue is found, forecast is the mean of the last min(3, len(history)) admissions, or 0 if history is empty.
- All forecasts clipped to nonnegative and checked for finiteness.

Applicability: At 161-203 day horizons, the closest same-week seasonal analogue from the
most recent prior year is the most informative seasonal signal. Using the first found
analogue in order 364, 728, 1092 should reduce drift from older seasons and lower MAE
on the seven long-lag origins. The equal-weight multi-year average (parent) increased MAE
from 334.04 to 345.23 on long-lag cases, while the most-recent analogue is more responsive
to the most recent seasonal pattern.

Deviation from parent: The parent's long-lag branch averaged all found seasonal analogues
(equal weight across 364, 728, 1092). This implementation uses only the first (most recent)
analogue found, prioritizing the most recent prior year's value.
"""

import json
import os
import pandas as pd
import numpy as np


def find_seasonal_analogue(df, target_date, tolerance_days=14):
    """Find the admissions value at the date in df closest to target_date.
    Returns None if no observation within tolerance_days of target_date.
    Ties resolved by earliest date."""
    if len(df) == 0:
        return None
    diffs = (df["date"] - target_date).abs()
    min_diff = diffs.min()
    if min_diff > pd.Timedelta(days=tolerance_days):
        return None
    # Find all rows with the minimum difference, pick the earliest date
    mask = diffs == min_diff
    candidates = df[mask]
    # Sort by date to resolve ties (earliest date wins)
    candidates = candidates.sort_values("date")
    return float(candidates["admissions"].iloc[0])


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback for zero observations
    if len(df) == 0:
        forecast = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": forecast}, f)
        return

    last_date = df["date"].iloc[-1]
    gap_days = (target_end_date - last_date).days

    if gap_days > 60:
        # Long lag: Most-Recent Long-Lag Seasonal Analogue
        forecast = None
        for offset in [364, 728, 1092]:
            seasonal_date = target_end_date - pd.Timedelta(days=offset)
            val = find_seasonal_analogue(df, seasonal_date)
            if val is not None:
                forecast = val
                break
        if forecast is None:
            n = min(3, len(df))
            forecast = float(df["admissions"].iloc[-n:].mean())
    elif gap_days <= 21:
        # Short lag: Multi-week level ratio (preserved from parent)
        seasonal_target_date = target_end_date - pd.Timedelta(days=364)
        seasonal_target_value = find_seasonal_analogue(df, seasonal_target_date)

        # Compute per-week ratios for last K=4 weeks (most recent first)
        K = 4
        n_weeks = min(K, len(df))
        ratios = []

        for i in range(n_weeks):
            week_idx = len(df) - 1 - i
            this_week_date = df["date"].iloc[week_idx]
            this_week_value = float(df["admissions"].iloc[week_idx])
            last_year_date = this_week_date - pd.Timedelta(days=364)
            last_year_value = find_seasonal_analogue(df, last_year_date)

            if last_year_value is not None and last_year_value > 0:
                ratios.append(this_week_value / last_year_value)

        if len(ratios) >= 2 and seasonal_target_value is not None:
            forecast = seasonal_target_value * float(np.median(ratios))
        else:
            # Fallback: parent's single-point ratio
            seasonal_last_date = last_date - pd.Timedelta(days=364)
            seasonal_last_value = find_seasonal_analogue(df, seasonal_last_date)

            seasonal_usable = (
                seasonal_target_value is not None
                and seasonal_last_value is not None
                and seasonal_last_value > 0
            )

            last_obs = float(df["admissions"].iloc[-1])
            if seasonal_usable:
                ratio = seasonal_target_value / seasonal_last_value
                forecast = last_obs * ratio
            else:
                forecast = last_obs
    else:
        # Medium lag (22-60 days): parent logic unchanged
        seasonal_target_date = target_end_date - pd.Timedelta(days=364)
        seasonal_last_date = last_date - pd.Timedelta(days=364)

        seasonal_analogue_target = find_seasonal_analogue(df, seasonal_target_date)
        seasonal_analogue_last = find_seasonal_analogue(df, seasonal_last_date)

        seasonal_usable = (
            seasonal_analogue_target is not None
            and seasonal_analogue_last is not None
            and seasonal_analogue_last > 0
        )

        n = min(3, len(df))
        recent_mean = float(df["admissions"].iloc[-n:].mean())
        if seasonal_usable:
            ratio = seasonal_analogue_target / seasonal_analogue_last
            forecast = recent_mean * ratio
        else:
            forecast = recent_mean

    # Clip to nonnegative
    forecast = max(0.0, float(forecast))

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```