

```python
"""Improved seasonal-analog forecast with robust trend estimation and
medium-gap trajectory projection.

Key improvements over parent (MAE 12013.656):
1. Three-year seasonal analog (52, 104, 156 weeks) with wider window (±42 days, σ=16)
   for a more robust seasonal baseline that tolerates inter-annual peak shifts.
2. Robust trend estimation using a trimmed weighted mean of YoY ratios (removes
   top/bottom 20%), wider same-season window (±60 days DOY), and wider clip [0.60, 1.50].
3. Medium-gap trajectory projection: for gaps of 2.5–10 weeks, estimate the recent
   weekly slope from the last 5 differences (recency-weighted) and project forward,
   blending with the seasonal estimate. This captures the current phase of the
   seasonal cycle that a pure analog would miss.
4. Slightly adjusted short-gap blend weights for smoother transition.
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

    # --- Multi-year seasonal analog (52, 104, 156 weeks) ---
    seasonal_estimates = []
    seasonal_weights = []

    for year_offset in [52, 104, 156]:
        target_prior = target_end_date - pd.Timedelta(weeks=year_offset)
        window_days = 42
        sigma = 16.0

        mask = (dates >= target_prior - pd.Timedelta(days=window_days)) & (
            dates <= target_prior + pd.Timedelta(days=window_days)
        )

        if mask.sum() >= 2:
            distances = np.abs((dates[mask] - target_prior).days)
            w = np.exp(-distances / sigma)
            estimate = float(np.average(values[mask], weights=w))
            year_w = 0.7 ** (year_offset // 52 - 1)
            seasonal_estimates.append(estimate)
            seasonal_weights.append(year_w)

    if seasonal_estimates:
        sw = np.array(seasonal_weights)
        se = np.array(seasonal_estimates)
        base_seasonal = float(np.average(se, weights=sw))
    else:
        base_seasonal = float(np.mean(values[-min(20, n):]))

    # --- Robust trend estimation (trimmed weighted mean of YoY ratios) ---
    target_doy = target_end_date.dayofyear

    ratios = []
    ratio_weights = []
    for i in range(n):
        obs_doy = dates[i].dayofyear
        doy_diff = min(abs(obs_doy - target_doy), 365 - abs(obs_doy - target_doy))
        if doy_diff > 60:
            continue

        obs_date = dates[i]
        prior_target = obs_date - pd.Timedelta(weeks=52)
        prior_mask = (dates >= prior_target - pd.Timedelta(days=14)) & (
            dates <= prior_target + pd.Timedelta(days=14)
        )
        if prior_mask.sum() >= 1:
            prior_val = float(values[prior_mask].mean())
            if prior_val > 200 and values[i] > 200:
                ratio = values[i] / prior_val
                ratios.append(ratio)
                recency_w = 0.85 ** (n - 1 - i)
                ratio_weights.append(recency_w)

    if len(ratios) >= 3:
        ratios_arr = np.array(ratios)
        rw = np.array(ratio_weights)
        total_w = float(rw.sum())
        if total_w > 0:
            # Trimmed weighted mean: discard top and bottom 20% of ratios
            n_trim = max(1, int(0.2 * len(ratios_arr)))
            if len(ratios_arr) > 2 * n_trim:
                sorted_idx = np.argsort(ratios_arr)
                keep = sorted_idx[n_trim:-n_trim]
                trend_factor = float(np.average(ratios_arr[keep], weights=rw[keep]))
            else:
                trend_factor = float(np.average(ratios_arr, weights=rw))
            trend_factor = float(np.clip(trend_factor, 0.60, 1.50))
            prediction = base_seasonal * trend_factor
        else:
            prediction = base_seasonal
    else:
        prediction = base_seasonal

    # --- Gap-based blending ---
    if 0 < gap_weeks <= 2.5:
        # Short gap: blend with recent exponential-smoothed level
        alpha = 0.45
        level = values[-1]
        for i in range(n - 1, max(n - 8, -1), -1):
            level = alpha * values[i] + (1 - alpha) * level
        blend_w = min(0.70, 0.30 + gap_weeks * 0.15)
        prediction = (1.0 - blend_w) * prediction + blend_w * level
    elif 2.5 < gap_weeks <= 10.0:
        # Medium gap: project recent trajectory forward
        K = min(5, n - 1)
        if K >= 2:
            diffs = np.diff(values[-(K + 1):])
            w_slope = np.arange(1, K + 1, dtype=float)
            slope = float(np.average(diffs, weights=w_slope))
            projected = values[-1] + slope * gap_weeks
            projected = max(0.0, projected)
        else:
            projected = values[-1]

        # Blend with seasonal estimate; weight increases gently with gap
        blend_w = min(0.40, 0.25 + 0.04 * (gap_weeks - 2.5))
        prediction = (1.0 - blend_w) * prediction + blend_w * projected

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