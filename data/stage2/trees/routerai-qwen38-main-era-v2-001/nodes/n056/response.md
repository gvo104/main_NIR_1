

```python
"""Improved seasonal forecasting with Gaussian kernel anchor and weighted median trend.

Improvements over parent:
1. Gaussian kernel (sigma=10) seasonal anchor replaces local linear fit,
   providing smoother and more stable estimates less sensitive to noisy points.
2. Weighted median trend (50/50 blend with weighted mean) is more robust
   to outlier year-over-year ratios than the parent's trimmed weighted mean.
3. Smooth sigmoid gap transition (center=14, width=10) replaces the hard
   switch at gap_days<=14, avoiding discontinuities in forecast behavior.
4. Wider matching tolerance (10 days vs 7) for trend pair identification,
   capturing more trend signal from the available history.
5. Seasonal quality factor adjusts blend weight based on anchor proximity
   to the ideal date, down-weighting unreliable seasonal estimates.
"""

import csv
import json
import math
from pathlib import Path
from datetime import datetime
import numpy as np


def main():
    with open("input/history.csv", newline="", encoding="utf-8") as f:
        history = list(csv.DictReader(f))

    with open("input/task.json", encoding="utf-8") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")
    dates = [datetime.strptime(r["date"], "%Y-%m-%d") for r in history]
    vals = np.array([float(r["admissions"]) for r in history])
    n = len(vals)

    base_date = dates[0]
    date_days = np.array([(d - base_date).days for d in dates], dtype=float)
    target_days = (target_end_date - base_date).days

    last_date = dates[-1]
    gap_days = (target_end_date - last_date).days

    # --- Gaussian kernel seasonal anchor ---
    def seasonal_anchor(offset_days, sigma=10.0):
        anchor_days = target_days - offset_days
        dists = np.abs(date_days - anchor_days)
        mask = dists <= 3.0 * sigma
        if mask.sum() == 0:
            return None, float(dists.min())
        d = dists[mask]
        y = vals[mask]
        w = np.exp(-0.5 * (d / sigma) ** 2)
        w_sum = np.sum(w)
        if w_sum < 1e-10:
            return None, float(d.min())
        pred = np.sum(w * y) / w_sum
        return float(max(0.0, pred)), float(d.min())

    s1, q1 = seasonal_anchor(364)
    s2, q2 = seasonal_anchor(728)

    # --- Trend estimation via weighted median of YoY log-ratios ---
    log_ratios = []
    ratio_weights = []

    for i in range(n):
        d_i = date_days[i]
        d_ly = d_i - 364
        dists_ly = np.abs(date_days - d_ly)
        ci = int(np.argmin(dists_ly))
        if dists_ly[ci] <= 10 and vals[ci] > 50 and vals[i] > 50:
            r = vals[i] / vals[ci]
            if 0.05 < r < 20.0:
                w = math.exp(-(target_days - d_i) / 60.0)
                log_ratios.append(math.log(r))
                ratio_weights.append(w)

    if len(log_ratios) >= 2:
        lr_arr = np.array(log_ratios)
        w_arr = np.array(ratio_weights)
        total_w = np.sum(w_arr)

        # Weighted median
        sorted_idx = np.argsort(lr_arr)
        lr_sorted = lr_arr[sorted_idx]
        w_sorted = w_arr[sorted_idx]
        cum_w = np.cumsum(w_sorted)
        median_idx = int(np.searchsorted(cum_w, 0.5 * total_w))
        median_idx = min(median_idx, len(lr_sorted) - 1)
        weighted_median = lr_sorted[median_idx]

        # Weighted mean
        weighted_mean = float(np.sum(lr_arr * w_arr) / total_w)

        # 50/50 blend for stability
        trend_log = 0.5 * weighted_median + 0.5 * weighted_mean
        trend_ratio = math.exp(trend_log)

        n_eff = len(log_ratios)
        if n_eff >= 10:
            clip_lo, clip_hi = 0.3, 3.0
        elif n_eff >= 5:
            clip_lo, clip_hi = 0.4, 2.5
        elif n_eff >= 3:
            clip_lo, clip_hi = 0.5, 2.0
        else:
            clip_lo, clip_hi = 0.55, 1.8
        trend_ratio = float(np.clip(trend_ratio, clip_lo, clip_hi))
    elif len(log_ratios) == 1:
        trend_ratio = float(np.clip(math.exp(log_ratios[0]), 0.5, 2.0))
    else:
        trend_ratio = 1.0

    # --- Recent momentum forecast ---
    n_sm = min(4, n)
    recent = vals[-n_sm:]
    mw = np.array([0.4, 0.3, 0.2, 0.1])[:n_sm]
    mw = mw / mw.sum()
    pred_momentum = float(np.sum(mw * recent))

    # --- Seasonal forecasts ---
    pred_seasonal_1y = None
    pred_seasonal_2y = None

    if s1 is not None and q1 <= 21:
        pred_seasonal_1y = s1 * trend_ratio

    if s2 is not None and q2 <= 21:
        pred_seasonal_2y = s2 * (trend_ratio ** 1.5)

    pred_seasonal = None
    if pred_seasonal_1y is not None and pred_seasonal_2y is not None:
        qw1 = math.exp(-q1 / 7.0)
        qw2 = math.exp(-q2 / 7.0)
        w1 = qw1 / (qw1 + qw2)
        w2 = qw2 / (qw1 + qw2)
        w1 = max(w1, 0.4)
        w2 = 1.0 - w1
        pred_seasonal = w1 * pred_seasonal_1y + w2 * pred_seasonal_2y
    elif pred_seasonal_1y is not None:
        pred_seasonal = pred_seasonal_1y
    elif pred_seasonal_2y is not None:
        pred_seasonal = pred_seasonal_2y

    # --- Blend momentum and seasonal via smooth sigmoid ---
    if pred_seasonal is not None:
        # Sigmoid centered at gap=14, width=10: increases with gap
        season_weight = 1.0 / (1.0 + math.exp(-(gap_days - 14.0) / 10.0))

        # Quality factor based on best available anchor proximity
        ref_q = q1 if s1 is not None else q2
        if ref_q <= 7:
            quality = 1.0
        elif ref_q <= 14:
            quality = 0.85
        elif ref_q <= 21:
            quality = 0.7
        else:
            quality = 0.5

        season_weight *= quality
        season_weight = max(0.1, min(0.95, season_weight))
        pred = season_weight * pred_seasonal + (1.0 - season_weight) * pred_momentum
    else:
        pred = pred_momentum

    pred = max(0.0, pred)

    Path("working").mkdir(parents=True, exist_ok=True)
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": pred}) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
```