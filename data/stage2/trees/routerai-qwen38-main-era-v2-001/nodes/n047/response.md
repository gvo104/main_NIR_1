

```python
"""Improved multi-year seasonal forecasting with multi-scale YoY ratio estimation.

Key improvements over parent:
1. Multi-scale YoY ratio: combines weekly and multi-week (4-wk, 8-wk) period
   ratios for more robust intensity estimation
2. Per-year ratio estimation: each seasonal year gets its own direct ratio
   computed from recent data vs that specific year
3. Variance-aware shrinkage: high-variance ratio estimates are pulled toward 1.0
   to prevent over-correction from noisy comparisons
4. Wider seasonal reference window (±4 weeks, σ=16) for smoother base estimates
5. Momentum-based recent projection instead of noisy linear trend extrapolation
6. Faster recency decay (0.5^k) so ratio-adjusted year-1 estimate dominates
"""

import csv
import json
from pathlib import Path
from datetime import datetime, timedelta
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

    last_date = dates[-1]
    gap_days = (target_end_date - last_date).days

    def find_closest(target_date, max_gap=14):
        diffs = np.array([(d - target_date).days for d in dates])
        abs_diffs = np.abs(diffs)
        idx = int(np.argmin(abs_diffs))
        if abs_diffs[idx] <= max_gap:
            return idx
        return None

    # --- Multi-scale YoY ratio estimation for year offset k ---
    def estimate_ratio(k):
        ratios = []
        weights = []

        # Weekly ratios (last 10 weeks, recency-weighted)
        n_weeks = min(10, n)
        for i in range(n_weeks):
            idx = n - 1 - i
            rd = dates[idx]
            rv = float(vals[idx])
            rd_k = rd - timedelta(days=364 * k)
            idx_c = find_closest(rd_k, max_gap=10)
            if idx_c is not None and vals[idx_c] > 30:
                r = rv / float(vals[idx_c])
                ratios.append(r)
                weights.append(0.85 ** i)

        # 4-week average ratio (more stable)
        if n >= 4:
            recent_4 = vals[-4:]
            target_4 = [dates[n - 4 + j] - timedelta(days=364 * k) for j in range(4)]
            ly_4 = []
            for td in target_4:
                idx_c = find_closest(td, max_gap=10)
                if idx_c is not None:
                    ly_4.append(float(vals[idx_c]))
            if len(ly_4) == 4 and np.mean(ly_4) > 50:
                r = float(np.mean(recent_4)) / float(np.mean(ly_4))
                ratios.append(r)
                weights.append(0.7)

        # 8-week average ratio (very stable)
        if n >= 8:
            recent_8 = vals[-8:]
            target_8 = [dates[n - 8 + j] - timedelta(days=364 * k) for j in range(8)]
            ly_8 = []
            for td in target_8:
                idx_c = find_closest(td, max_gap=10)
                if idx_c is not None:
                    ly_8.append(float(vals[idx_c]))
            if len(ly_8) == 8 and np.mean(ly_8) > 50:
                r = float(np.mean(recent_8)) / float(np.mean(ly_8))
                ratios.append(r)
                weights.append(0.5)

        if not ratios:
            return None

        w = np.array(weights)
        w = w / w.sum()
        ratio = float(np.average(ratios, weights=w))

        # Variance-aware shrinkage: if ratios are inconsistent, pull toward 1.0
        var = float(np.average((np.array(ratios) - ratio) ** 2, weights=w))
        cv = np.sqrt(var) / max(abs(ratio), 0.1)
        if cv > 0.25:
            shrink = 0.25 / cv
            ratio = 1.0 + (ratio - 1.0) * shrink

        return float(np.clip(ratio, 0.35, 2.8))

    # --- Build seasonal estimates from multiple years ---
    estimates = []
    est_weights = []

    for k in range(1, 5):
        target_k = target_end_date - timedelta(days=364 * k)

        # ±4 weeks window with Gaussian weights (σ=16)
        offsets = [-28, -21, -14, -7, 0, 7, 14, 21, 28]
        window_vals = []
        window_weights = []
        for off in offsets:
            t = target_k + timedelta(days=off)
            idx = find_closest(t, max_gap=10)
            if idx is not None:
                window_vals.append(float(vals[idx]))
                window_weights.append(np.exp(-((off / 16.0) ** 2)))

        if not window_vals:
            continue

        w = np.array(window_weights)
        w = w / w.sum()
        seasonal_ref = float(np.dot(w, window_vals))

        # Per-year ratio (direct comparison to k years ago)
        ratio_k = estimate_ratio(k)
        if ratio_k is not None:
            est = seasonal_ref * ratio_k
        else:
            est = seasonal_ref

        estimates.append(est)
        est_weights.append(0.5 ** (k - 1))

    # --- Combine seasonal estimates ---
    if estimates:
        w = np.array(est_weights)
        w = w / w.sum()
        seasonal_pred = float(np.dot(w, estimates))
    else:
        seasonal_pred = None

    # --- Recent estimates ---
    n_recent = min(6, n)
    recent_vals = vals[-n_recent:]

    # EWMA with λ=0.7 (half-life ~2 weeks)
    ew_w = np.array([0.7 ** i for i in range(n_recent)])
    ew_w = ew_w / ew_w.sum()
    recent_ew = float(np.dot(ew_w, recent_vals))

    # 4-week simple average as a stable level
    n_avg = min(4, n)
    recent_avg = float(np.mean(vals[-n_avg:]))

    # Combined recent level
    recent_level = 0.6 * recent_ew + 0.4 * recent_avg

    # Momentum-based projection (more robust than linear fit on few points)
    if n >= 4:
        last_2 = float(np.mean(vals[-2:]))
        prev_2 = float(np.mean(vals[-4:-2]))
        momentum = last_2 - prev_2
        recent_proj = float(vals[-1] + momentum * (gap_days / 14.0))
        recent_proj = max(0.0, recent_proj)
    else:
        recent_proj = float(vals[-1])

    # Blend level and projection based on gap
    if gap_days <= 7:
        recent_val = 0.5 * recent_proj + 0.5 * recent_level
    elif gap_days <= 14:
        recent_val = 0.3 * recent_proj + 0.7 * recent_level
    elif gap_days <= 28:
        recent_val = 0.1 * recent_proj + 0.9 * recent_level
    else:
        recent_val = recent_level

    # --- Final blend between recent and seasonal ---
    if seasonal_pred is None:
        pred = recent_val
    elif gap_days <= 5:
        pred = recent_val
    elif gap_days <= 35:
        t = np.clip((gap_days - 5) / 30.0, 0.0, 1.0)
        w_seasonal = t * t * (3.0 - 2.0 * t)  # smoothstep
        pred = (1.0 - w_seasonal) * recent_val + w_seasonal * seasonal_pred
    else:
        pred = seasonal_pred

    # Safety
    if not np.isfinite(pred) or pred < 0:
        pred = max(0.0, float(np.median(vals)))

    Path("working").mkdir(parents=True, exist_ok=True)
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": float(pred)}) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
```