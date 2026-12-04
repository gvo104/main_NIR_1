

```python
"""Improved weekly US influenza hospital admission forecasting.

Key improvements over parent:
1. Seasonal reference uses weighted ±2 week window (prioritizes exact match, robust to gaps)
2. Only 3 prior years (4th is too noisy given limited history lengths)
3. Ratio computed from up to 8 most recent comparable pairs with exponential recency weighting
4. Higher minimum threshold (500) for ratio pairs to avoid off-season noise
5. Tighter ratio clip [0.65, 1.6] for stability
6. Faster seasonal transition (tau=18 vs 25)
7. Removed trend component to reduce noise in moderate-gap regime
8. EW decay 0.7 with 5-week window for recent component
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

    # --- Seasonal references: weighted ±2 week window per prior year ---
    seasonal_refs = []
    for k in range(1, 4):
        target_k = target_end_date - timedelta(days=364 * k)
        offsets_weights = [(-14, 0.05), (-7, 0.25), (0, 0.50), (7, 0.25), (14, 0.05)]
        week_vals = []
        week_weights = []
        for offset, wt in offsets_weights:
            t = target_k + timedelta(days=offset)
            idx = find_closest(t, max_gap=10)
            if idx is not None:
                week_vals.append(float(vals[idx]))
                week_weights.append(wt)
        if week_vals:
            w_arr = np.array(week_weights)
            w_arr = w_arr / w_arr.sum()
            seasonal_refs.append(float(np.dot(w_arr, week_vals)))

    # --- Recent estimate: EW of last 5 weeks ---
    n_recent = min(5, n)
    decay = 0.7
    ew_w = np.array([decay ** i for i in range(n_recent)])
    ew_w = ew_w / ew_w.sum()
    recent_val = float(np.dot(ew_w, vals[-n_recent:]))

    # --- Seasonal prediction with level adjustment ---
    if not seasonal_refs:
        seasonal_pred = recent_val
    else:
        w_years = np.array([0.50, 0.30, 0.20])[: len(seasonal_refs)]
        w_years = w_years / w_years.sum()
        seasonal_base = float(np.dot(w_years, seasonal_refs))

        # Level adjustment via year-over-year ratios (only when gap is moderate)
        ratio = 1.0
        if gap_days <= 90 and n >= 8:
            ratios = []
            ratio_wts = []
            n_c = min(8, n)
            for i in range(n_c):
                rd = dates[-(i + 1)]
                rd_ly = rd - timedelta(days=364)
                idx_c = find_closest(rd_ly, max_gap=10)
                if idx_c is not None and vals[idx_c] > 500 and vals[-(i + 1)] > 500:
                    r = float(vals[-(i + 1)] / vals[idx_c])
                    if 0.35 < r < 2.8:
                        ratios.append(r)
                        ratio_wts.append(0.8 ** i)
            if len(ratios) >= 3:
                ratios_arr = np.array(ratios)
                wts_arr = np.array(ratio_wts)
                wts_arr = wts_arr / wts_arr.sum()
                if len(ratios_arr) >= 5:
                    sorted_idx = np.argsort(ratios_arr)
                    trimmed = ratios_arr[sorted_idx][1:-1]
                    trimmed_wts = wts_arr[sorted_idx][1:-1]
                    trimmed_wts = trimmed_wts / trimmed_wts.sum()
                    ratio = float(np.average(trimmed, weights=trimmed_wts))
                else:
                    ratio = float(np.average(ratios_arr, weights=wts_arr))
                ratio = float(np.clip(ratio, 0.65, 1.6))

        seasonal_pred = seasonal_base * ratio

    # --- Blending ---
    tau = 18.0
    w_recent = float(np.exp(-gap_days / tau))
    w_recent = min(w_recent, 0.92)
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