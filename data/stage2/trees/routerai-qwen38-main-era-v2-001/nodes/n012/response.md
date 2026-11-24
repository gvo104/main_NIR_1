

```python
"""Improved weekly US influenza hospital admission forecasting.

Improvements over parent:
1. Individual week-ratio median for level adjustment (more robust than ratio of medians)
2. Extended ratio applicability to gap ≤ 70 days with dual threshold filter (>200 both sides)
3. Smooth exponential blending (tau=28) replacing piecewise-linear
4. Longer recent window (6 weeks, 0.7 decay) for stability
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

    # Seasonal references from prior years
    seasonal_refs = []
    for k in range(1, 4):
        target_k = target_end_date - timedelta(days=364 * k)
        idx = find_closest(target_k, max_gap=14)
        if idx is not None:
            seasonal_refs.append(float(vals[idx]))

    # Recent estimate: EW of last 6 weeks with 0.7 decay
    n_recent = min(6, n)
    decay = 0.7
    ew_w = np.array([decay**i for i in range(n_recent)])
    ew_w = ew_w / ew_w.sum()
    recent_val = float(np.dot(ew_w, vals[-n_recent:]))

    # Seasonal prediction
    if not seasonal_refs:
        seasonal_pred = recent_val
    else:
        # Weighted average (recency-weighted)
        w = np.array([0.5, 0.3, 0.2])[:len(seasonal_refs)]
        w = w / w.sum()
        seasonal_base = float(np.dot(w, seasonal_refs))

        # Level adjustment via individual week ratios (median of ratios)
        ratio = 1.0
        if gap_days <= 70 and n >= 10:
            ratios = []
            n_c = min(6, n)
            for i in range(n_c):
                rd = dates[-(i + 1)]
                rd_ly = rd - timedelta(days=364)
                idx_c = find_closest(rd_ly, max_gap=10)
                if idx_c is not None and vals[idx_c] > 200 and vals[-(i + 1)] > 200:
                    ratios.append(float(vals[-(i + 1)] / vals[idx_c]))
            if len(ratios) >= 3:
                ratio = float(np.median(ratios))
                ratio = float(np.clip(ratio, 0.4, 2.5))

        seasonal_pred = seasonal_base * ratio

    # Smooth exponential blending
    tau = 28.0
    w_recent = float(np.exp(-gap_days / tau))
    w_recent = min(w_recent, 0.95)

    pred = w_recent * recent_val + (1.0 - w_recent) * seasonal_pred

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