

```python
"""Improved influenza forecasting with wider seasonal windows, stable trend estimation, and smooth gap transition.

Improvements over parent:
1. Wider distance decay for trend ratio (80 vs 50 days) incorporating more YoY pairs
   for a more stable estimate without aggressive trimming.
2. Wider seasonal anchor window (35 vs 28 days) with slightly relaxed decay (12 vs 10 days)
   for a more stable local linear fit when data is sparse.
3. Smooth blend between recent-trend and seasonal predictions over gap 0-42 days,
   replacing the parent's abrupt cutoff at 14 days.
4. Slightly wider clip range for trend ratio with large samples (0.3-4.0 vs 0.3-3.5).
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

    # --- Trend ratio estimation ---
    log_ratios = []
    ratio_dists = []

    for i in range(n):
        d_i = date_days[i]
        d_ly = d_i - 364
        dists = np.abs(date_days - d_ly)
        ci = int(np.argmin(dists))
        if dists[ci] <= 7 and vals[ci] > 30 and vals[i] > 30:
            r = vals[i] / vals[ci]
            if 0.15 < r < 8.0:
                log_ratios.append(math.log(r))
                ratio_dists.append(abs(d_i - (target_days - 364)))

    if len(log_ratios) >= 2:
        lr_arr = np.array(log_ratios)
        dist_arr = np.array(ratio_dists)
        weights = np.exp(-dist_arr / 80.0)

        trend_ratio = math.exp(float(np.sum(lr_arr * weights) / np.sum(weights)))

        n_eff = len(log_ratios)
        if n_eff >= 10:
            clip_lo, clip_hi = 0.3, 4.0
        elif n_eff >= 6:
            clip_lo, clip_hi = 0.4, 3.0
        elif n_eff >= 3:
            clip_lo, clip_hi = 0.5, 2.5
        else:
            clip_lo, clip_hi = 0.6, 2.0
        trend_ratio = float(np.clip(trend_ratio, clip_lo, clip_hi))
    elif len(log_ratios) == 1:
        trend_ratio = float(np.clip(math.exp(log_ratios[0]), 0.5, 2.0))
    else:
        trend_ratio = 1.0

    # --- Seasonal anchor with local linear fit ---
    def get_seasonal_anchor(offset_days, window=35):
        anchor_days = target_days - offset_days
        dists = np.abs(date_days - anchor_days)
        mask = dists <= window

        if mask.sum() == 0:
            return None, float(dists.min())

        x = date_days[mask]
        y = vals[mask]
        d = dists[mask]

        if len(y) == 1:
            return float(y[0]), float(d[0])

        w = np.exp(-d / 12.0)
        w_sum = np.sum(w)
        if w_sum <= 0:
            return None, float(d[0])

        x_w = np.sum(w * x) / w_sum
        y_w = np.sum(w * y) / w_sum
        Sxx = np.sum(w * (x - x_w) ** 2)
        Sxy = np.sum(w * (x - x_w) * (y - y_w))

        if Sxx > 1e-6:
            slope = Sxy / Sxx
            intercept = y_w - slope * x_w
            pred = intercept + slope * anchor_days
            # Sanity: fall back to weighted mean if extrapolation is extreme
            if y_w > 0 and (pred < 0.15 * y_w or pred > 6.0 * y_w):
                pred = y_w
        else:
            pred = y_w

        return float(max(0.0, pred)), float(d.min())

    seasonal_1y, s1_gap = get_seasonal_anchor(364)
    seasonal_2y, s2_gap = get_seasonal_anchor(728)

    # --- Recent prediction ---
    recent_n = min(4, n)
    recent = vals[-recent_n:]
    w_recent = np.array([0.4, 0.3, 0.2, 0.1])[:recent_n]
    w_recent = w_recent / w_recent.sum()
    pred_recent = float(np.sum(w_recent * recent))

    # --- Seasonal prediction ---
    pred_seasonal = None
    has_1y = seasonal_1y is not None and s1_gap <= 28
    has_2y = seasonal_2y is not None and s2_gap <= 28

    if has_1y:
        pred_seasonal = seasonal_1y * trend_ratio

    if has_2y:
        p2 = seasonal_2y * (trend_ratio ** 1.5)
        if has_1y:
            q1 = math.exp(-s1_gap / 10.0)
            q2 = math.exp(-s2_gap / 10.0)
            w1 = q1 / (q1 + q2)
            w1 = max(w1, 0.5)
            pred_seasonal = w1 * (seasonal_1y * trend_ratio) + (1.0 - w1) * p2
        else:
            pred_seasonal = p2

    # --- Final prediction with smooth gap transition ---
    if pred_seasonal is not None:
        # Blend weight: 1.0 at gap=0 (fully recent), 0.0 at gap>=42 (fully seasonal)
        blend_w = max(0.0, min(1.0, 1.0 - gap_days / 42.0))
        pred = (1.0 - blend_w) * pred_seasonal + blend_w * pred_recent
    else:
        if gap_days <= 21:
            pred = pred_recent
        else:
            # Damped trend extrapolation
            if recent_n >= 3:
                x = np.arange(recent_n, dtype=float)
                slope = np.polyfit(x, recent, 1)[0]
                steps = gap_days / 7.0
                damping = 0.75 ** steps
                pred = float(recent[-1] + slope * steps * damping)
                pred = max(0.0, pred)
            else:
                pred = pred_recent * 0.8

    pred = max(0.0, pred)

    Path("working").mkdir(parents=True, exist_ok=True)
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": pred}) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
```