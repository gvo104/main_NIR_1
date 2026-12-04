

```python
"""Improved seasonal-analog forecast for weekly US influenza hospital
admissions.

Improvements over the parent (MAE 15808.64):
1. Multi-year seasonal analog: averages analogs from 52 and 104 weeks prior
   with recency weighting (0.6^k), reducing sensitivity to a single year's
   anomaly.
2. Same-season trend: YoY ratios are restricted to observations within ±55
   days of the target's day-of-year, preventing off-season ratios from
   biasing the level adjustment.
3. Wider seasonal window (±5 weeks vs ±4) with the same exponential decay
   (σ=14 days) to better accommodate inter-annual season shifts of 2-3 weeks.
4. Wider trend clip [0.70, 1.40] vs parent's [0.85, 1.15], avoiding
   systematic under-correction when the true year-over-year level shift is
   large.
5. Adaptive short-gap blend: for gaps ≤ 2.5 weeks the forecast is a convex
   combination of the seasonal estimate and a recent exponential-smoothed
   level, with the blend weight increasing as the gap shrinks.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path


def main():
    history = pd.read_csv("input/history.csv", parse_dates=["date"])
    task = json.loads(Path("input/task.json").read_text())
    target_end_date = pd.Timestamp(task["target_end_date"])

    history = history.sort_values("date").reset_index(drop=True)
    dates = pd.DatetimeIndex(history["date"])
    values = history["admissions"].values.astype(float)
    n = len(values)

    last_date = dates[-1]
    gap_days = int((target_end_date - last_date).days)
    gap_weeks = gap_days / 7.0

    # --- Multi-year seasonal analog ---
    seasonal_estimates = []
    seasonal_weights = []

    for year_offset in [52, 104]:
        target_prior = target_end_date - pd.Timedelta(weeks=year_offset)
        window_days = 35
        sigma = 14.0

        mask = (
            (dates >= target_prior - pd.Timedelta(days=window_days))
            & (dates <= target_prior + pd.Timedelta(days=window_days))
        )

        if mask.sum() >= 2:
            distances = np.abs((dates[mask] - target_prior).days)
            w = np.exp(-distances / sigma)
            estimate = float(np.average(values[mask], weights=w))
            year_w = 0.6 ** (year_offset // 52 - 1)
            seasonal_estimates.append(estimate)
            seasonal_weights.append(year_w)

    if seasonal_estimates:
        sw = np.array(seasonal_weights)
        se = np.array(seasonal_estimates)
        base_seasonal = float(np.average(se, weights=sw))
    else:
        base_seasonal = float(np.mean(values[-min(20, n):]))

    # --- Same-season trend estimation ---
    target_doy = target_end_date.dayofyear

    ratios = []
    ratio_weights = []
    for i in range(n):
        obs_doy = dates[i].dayofyear
        doy_diff = min(abs(obs_doy - target_doy), 365 - abs(obs_doy - target_doy))
        if doy_diff > 55:
            continue

        obs_date = dates[i]
        prior_target = obs_date - pd.Timedelta(weeks=52)
        prior_mask = (
            (dates >= prior_target - pd.Timedelta(days=10))
            & (dates <= prior_target + pd.Timedelta(days=10))
        )
        if prior_mask.sum() >= 1:
            prior_val = float(values[prior_mask].mean())
            if prior_val > 300 and values[i] > 300:
                ratio = values[i] / prior_val
                ratios.append(ratio)
                recency_w = 0.82 ** (n - 1 - i)
                ratio_weights.append(recency_w)

    if len(ratios) >= 3:
        ratios_arr = np.array(ratios)
        rw = np.array(ratio_weights)
        total_w = float(rw.sum())
        if total_w > 0:
            trend_factor = float(np.average(ratios_arr, weights=rw))
            trend_factor = float(np.clip(trend_factor, 0.70, 1.40))
            prediction = base_seasonal * trend_factor
        else:
            prediction = base_seasonal
    else:
        prediction = base_seasonal

    # --- Short-gap blend ---
    if 0 < gap_weeks <= 2.5:
        alpha = 0.45
        level = values[-1]
        for i in range(n - 1, max(n - 8, -1), -1):
            level = alpha * values[i] + (1 - alpha) * level
        blend_w = min(0.65, 0.25 + gap_weeks * 0.15)
        prediction = (1.0 - blend_w) * prediction + blend_w * level

    # Safety: ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = float(np.mean(values[-min(10, n):]))
    prediction = max(0.0, float(prediction))

    Path("working").mkdir(exist_ok=True)
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": round(prediction, 2)}) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
```