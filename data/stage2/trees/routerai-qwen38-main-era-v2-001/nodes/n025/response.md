

```python
"""
Improved weekly US influenza hospital admission forecasting.

Improvements over parent:
1. Fixed EW weighting bug: most recent observation now receives the highest
   weight (parent had reversed weights, over-weighting older data)
2. Exponentially-weighted 3-week seasonal window for robust seasonal references
3. Hard gap-based blending: 40% recent (gap<21), 15% (gap<70), 0% (gap>=70)
4. Conservative 13-week season-level ratio, only when gap <= 60, clipped [0.6, 1.8]
5. Inverse-year weighting for multi-year seasonal references
6. Safety clip to [0, 2*max_history]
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

    # --- Seasonal references (smoothed, multi-year) ---
    seasonal_refs = []
    seasonal_weights = []
    for k in range(1, 4):
        target_k = target_end_date - timedelta(days=364 * k)
        avg = seasonal_window_avg(target_k, half_width=1, max_gap=14)
        if avg is not None:
            seasonal_refs.append(avg)
            seasonal_weights.append(1.0 / k)

    # --- Recent estimate (corrected EW: most recent gets highest weight) ---
    n_recent = min(6, n)
    decay = 0.7
    ew_w = np.array([decay ** (n_recent - 1 - i) for i in range(n_recent)])
    ew_w = ew_w / ew_w.sum()
    recent_val = float(np.dot(ew_w, vals[-n_recent:]))

    # --- Seasonal prediction ---
    if not seasonal_refs:
        seasonal_pred = recent_val
    else:
        w = np.array(seasonal_weights)
        w = w / w.sum()
        seasonal_base = float(np.dot(w, seasonal_refs))

        # Level adjustment: 13-week season-level comparison
        ratio = 1.0
        if gap_days <= 60 and n >= 26:
            n_c = 13
            recent_mean = float(np.mean(vals[-n_c:]))
            prior_vals = []
            for i in range(n_c):
                rd = dates[-(n_c - i)] - timedelta(days=364)
                idx_c = find_closest(rd, max_gap=10)
                if idx_c is not None and vals[idx_c] > 100:
                    prior_vals.append(vals[idx_c])
            if len(prior_vals) >= 8 and float(np.mean(prior_vals)) > 100:
                ratio = recent_mean / float(np.mean(prior_vals))
                ratio = float(np.clip(ratio, 0.6, 1.8))

        seasonal_pred = seasonal_base * ratio

    # --- Adaptive blending based on gap ---
    if gap_days < 21:
        w_recent = 0.4
    elif gap_days < 70:
        w_recent = 0.15
    else:
        w_recent = 0.0

    pred = w_recent * recent_val + (1.0 - w_recent) * seasonal_pred

    # --- Safety: clip to reasonable range ---
    max_hist = float(np.max(vals))
    pred = max(0.0, min(pred, max_hist * 2.0))

    if not np.isfinite(pred) or pred < 0:
        pred = max(0.0, float(np.median(vals)))

    Path("working").mkdir(parents=True, exist_ok=True)
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": float(pred)}) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
```