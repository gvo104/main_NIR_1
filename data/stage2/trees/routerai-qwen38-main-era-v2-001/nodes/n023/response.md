

```python
"""Multi-year seasonal forecasting with per-year YoY ratio estimation.

Key improvements over parent:
1. Per-year ratio estimation: each seasonal year (1, 2, 3, 4) gets its own
   independent YoY intensity ratio, making the forecast more robust to
   single-year anomalies
2. Always apply ratio adjustment (removed the gap<=56 restriction), so
   large-gap forecasts also benefit from intensity scaling
3. Wider seasonal reference window (+-3 weeks with Gaussian weights) for
   more stable seasonal base estimates
4. Up to 4 years of seasonal data with exponential recency weighting
5. Recency-weighted ratio estimation (more recent comparisons dominate)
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

    # --- Estimate YoY ratio for a given year offset k ---
    def estimate_ratio(k, n_points=8):
        n_c = min(n_points, n)
        recent_d = dates[-n_c:]
        recent_v = vals[-n_c:]
        ratios = []
        weights = []
        for i, (rd, rv) in enumerate(zip(recent_d, recent_v)):
            rd_k = rd - timedelta(days=364 * k)
            idx_c = find_closest(rd_k, max_gap=10)
            if idx_c is not None and float(vals[idx_c]) > 20:
                r = float(rv) / float(vals[idx_c])
                ratios.append(r)
                weights.append(0.8 ** i)
        if len(ratios) >= 2:
            w = np.array(weights)
            w = w / w.sum()
            ratio = float(np.average(ratios, weights=w))
            return float(np.clip(ratio, 0.3, 3.0))
        elif len(ratios) == 1:
            return float(np.clip(ratios[0], 0.3, 3.0))
        return None

    # --- Build seasonal estimates from multiple years ---
    estimates = []
    est_weights = []

    for k in range(1, 5):
        target_k = target_end_date - timedelta(days=364 * k)

        # Wider window: +/- 3 weeks with Gaussian weights
        offsets = [-21, -14, -7, 0, 7, 14, 21]
        window_vals = []
        window_weights = []
        for off in offsets:
            t = target_k + timedelta(days=off)
            idx = find_closest(t, max_gap=10)
            if idx is not None:
                window_vals.append(float(vals[idx]))
                window_weights.append(np.exp(-(off / 14.0) ** 2))

        if not window_vals:
            continue

        w = np.array(window_weights)
        w = w / w.sum()
        seasonal_ref = float(np.dot(w, window_vals))

        # Per-year ratio
        ratio_k = estimate_ratio(k)
        if ratio_k is not None:
            est = seasonal_ref * ratio_k
        else:
            est = seasonal_ref

        estimates.append(est)
        est_weights.append(0.55 ** (k - 1))

    # --- Combine seasonal estimates ---
    if estimates:
        w = np.array(est_weights)
        w = w / w.sum()
        seasonal_pred = float(np.dot(w, estimates))
    else:
        seasonal_pred = None

    # --- Recent estimates ---
    n_recent = min(4, n)
    recent_vals = vals[-n_recent:]
    recent_dates = dates[-n_recent:]

    ew_w = np.array([0.72 ** i for i in range(n_recent)])
    ew_w = ew_w / ew_w.sum()
    recent_ew = float(np.dot(ew_w, recent_vals))

    if n_recent >= 3:
        x = np.array([(d - last_date).days for d in recent_dates], dtype=float)
        if np.ptp(x) > 0:
            coeffs = np.polyfit(x, recent_vals.astype(float), 1)
            recent_trend = max(0.0, float(np.polyval(coeffs, gap_days)))
        else:
            recent_trend = float(recent_vals[-1])
    else:
        recent_trend = float(recent_vals[-1])

    if gap_days <= 14:
        recent_val = 0.4 * recent_trend + 0.6 * recent_ew
    elif gap_days <= 28:
        recent_val = 0.2 * recent_trend + 0.8 * recent_ew
    else:
        recent_val = recent_ew

    # --- Final blend ---
    if seasonal_pred is None:
        pred = recent_val
    elif gap_days <= 7:
        pred = recent_val
    elif gap_days <= 35:
        t = np.clip((gap_days - 7) / 28.0, 0.0, 1.0)
        w_recent = 1.0 - t * t * (3.0 - 2.0 * t)
        pred = w_recent * recent_val + (1.0 - w_recent) * seasonal_pred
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