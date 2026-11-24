

```python
"""
Improved weekly US influenza hospital admission forecasting.

Key improvements over parent:
1. Smooth gap-based blending (replaces hard 40/15/0 step thresholds with a
   continuous decay function, giving finer-grained trust to recent data)
2. Median-based level adjustment (more robust to outliers than mean)
3. Up to 4 prior years for seasonal references (was 3)
4. 8-week recent EW with decay 0.75 (was 6-week, decay 0.7)
5. Wider safety clip (2.5x max instead of 2x) to avoid clipping valid peaks
6. Slightly relaxed ratio clip [0.5, 2.0] (was [0.6, 1.8])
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

    def seasonal_window_avg(target_date, half_width=1, max_gap=14):
        """Exponentially-weighted average of up to (2*half_width+1) weeks."""
        values = []
        weights = []
        for offset in range(-half_width, half_width + 1):
            t = target_date + timedelta(weeks=offset)
            idx = find_closest(t, max_gap=max_gap)
            if idx is not None:
                values.append(vals[idx])
                weights.append(np.exp(-abs(offset) * 0.5))
        if values:
            w = np.array(weights)
            w = w / w.sum()
            return float(np.dot(w, np.array(values)))
        return None

    # --- Seasonal references (multi-year, up to 4 prior years) ---
    seasonal_refs = []
    seasonal_weights = []
    for k in range(1, 5):
        target_k = target_end_date - timedelta(days=364 * k)
        avg = seasonal_window_avg(target_k, half_width=1, max_gap=14)
        if avg is not None:
            seasonal_refs.append(avg)
            seasonal_weights.append(1.0 / k)

    # --- Recent estimate (8-week EW, decay 0.75) ---
    n_recent = min(8, n)
    decay = 0.75
    ew_w = np.array([decay ** (n_recent - 1 - i) for i in range(n_recent)])
    ew_w = ew_w / ew_w.sum()
    recent_val = float(np.dot(ew_w, vals[-n_recent:]))

    # --- Seasonal prediction with level adjustment ---
    if not seasonal_refs:
        seasonal_pred = recent_val
    else:
        w = np.array(seasonal_weights)
        w = w / w.sum()
        seasonal_base = float(np.dot(w, np.array(seasonal_refs)))

        # Median-based 13-week level ratio (only when gap is small enough
        # that recent data is in the same season)
        ratio = 1.0
        if gap_days <= 60 and n >= 26:
            n_c = 13
            recent_median = float(np.median(vals[-n_c:]))
            prior_vals = []
            for i in range(n_c):
                rd = dates[-(n_c - i)] - timedelta(days=364)
                idx_c = find_closest(rd, max_gap=10)
                if idx_c is not None:
                    prior_vals.append(vals[idx_c])
            if len(prior_vals) >= 8:
                prior_median = float(np.median(prior_vals))
                if prior_median > 50:
                    ratio = recent_median / prior_median
                    ratio = float(np.clip(ratio, 0.5, 2.0))

        seasonal_pred = seasonal_base * ratio

    # --- Smooth gap-based blending ---
    # gap=0 -> 0.5, gap=7 -> ~0.4, gap=14 -> ~0.3, gap=21 -> 0.2,
    # gap=42 -> ~0.1, gap>=60 -> 0.0
    if gap_days <= 0:
        w_recent = 0.5
    elif gap_days < 21:
        w_recent = 0.5 - 0.3 * (gap_days / 21.0)
    elif gap_days < 60:
        w_recent = 0.2 * max(0.0, 1.0 - (gap_days - 21.0) / 39.0)
    else:
        w_recent = 0.0

    pred = w_recent * recent_val + (1.0 - w_recent) * seasonal_pred

    # --- Safety clip ---
    max_hist = float(np.max(vals))
    pred = max(0.0, min(pred, max_hist * 2.5))

    if not np.isfinite(pred) or pred < 0:
        pred = max(0.0, float(np.median(vals)))

    Path("working").mkdir(parents=True, exist_ok=True)
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": float(pred)}) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
```