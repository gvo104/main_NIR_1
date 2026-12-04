```python
"""Improved weekly US influenza hospital admission forecasting.

Improvements over parent:
1. Wider seasonal window (±2 weeks) with Gaussian kernel (sigma=10d) for robustness to seasonal timing shifts
2. Weighted geometric mean ratio for level adjustment (more appropriate for multiplicative relationships, recency-weighted)
3. Removed trend component to reduce noise
4. Slightly larger tau (30 vs 25) for smoother recency-to-seasonal transition
5. EW decay 0.8 for recent estimate (slightly smoother than 0.75)
6. Slightly more permissive ratio bounds [0.4, 2.5] vs [0.5, 2.0]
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

    # --- Seasonal references with wider window (±2 weeks) and Gaussian kernel ---
    seasonal_refs = []
    for k in range(1, 5):  # Up to 4 prior years
        target_k = target_end_date - timedelta(days=364 * k)
        week_vals = []
        week_weights = []
        for offset in [-14, -7, 0, 7, 14]:
            t = target_k + timedelta(days=offset)
            idx = find_closest(t, max_gap=10)
            if idx is not None:
                week_vals.append(float(vals[idx]))
                # Gaussian kernel with sigma=10 days
                wt = np.exp(-0.5 * (offset / 10.0) ** 2)
                week_weights.append(wt)
        if week_vals:
            w_arr = np.array(week_weights)
            w_arr = w_arr / w_arr.sum()
            seasonal_refs.append(float(np.dot(w_arr, week_vals)))

    # --- Recent estimate: EW of last 5 weeks ---
    n_recent = min(5, n)
    decay = 0.8
    ew_w = np.array([decay ** i for i in range(n_recent)])
    ew_w = ew_w / ew_w.sum()
    recent_val = float(np.dot(ew_w, vals[-n_recent:]))

    # --- Seasonal prediction with level adjustment ---
    if not seasonal_refs:
        seasonal_pred = recent_val
    else:
        # Recency-weighted average of prior years
        w_years = np.array([0.45, 0.25, 0.18, 0.12])[: len(seasonal_refs)]
        w_years = w_years / w_years.sum()
        seasonal_base = float(np.dot(w_years, seasonal_refs))

        # Level adjustment via weighted geometric mean of ratios
        ratio = 1.0
        if gap_days <= 120 and n >= 10:
            ratios = []
            ratio_weights = []
            n_c = min(12, n)
            for i in range(n_c):
                rd = dates[-(i + 1)]
                rd_ly = rd - timedelta(days=364)
                idx_c = find_closest(rd_ly, max_gap=10)
                if idx_c is not None and vals[idx_c] > 50 and vals[-(i + 1)] > 50:
                    r = float(vals[-(i + 1)] / vals[idx_c])
                    if 0.3 < r < 3.0:
                        ratios.append(r)
                        # Weight by recency: half-life ~4 weeks
                        rw = 0.5 ** (i / 4.0)
                        ratio_weights.append(rw)
            if len(ratios) >= 3:
                ratios_arr = np.array(ratios)
                rw_arr = np.array(ratio_weights)
                # Weighted geometric mean
                log_ratios = np.log(ratios_arr)
                weighted_log = np.dot(rw_arr, log_ratios) / np.sum(rw_arr)
                ratio = float(np.exp(weighted_log))
                ratio = float(np.clip(ratio, 0.4, 2.5))

        seasonal_pred = seasonal_base * ratio

    # --- Blending ---
    tau = 30.0
    w_recent = float(np.exp(-gap_days / tau))
    w_recent = min(w_recent, 0.9)

    w_seasonal = 1.0 - w_recent

    pred = w_recent * recent_val + w_seasonal * seasonal_pred

    # Safety: ensure finite nonnegative
    if not np.isfinite(pred) or pred < 0:
        pred = max(0.0, float(np.median(vals)))

    Path("working").mkdir(parents=True, exist_ok=True)
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": float(pred)}) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
```