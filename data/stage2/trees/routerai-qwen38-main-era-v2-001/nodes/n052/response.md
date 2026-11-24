

```python
"""
Weekly US influenza hospital admission forecasting - improved seasonal model.

Improvements over parent:
1. Wider seasonal reference window (5 weeks vs 3) with exponential decay for
   more robust seasonal anchoring against single-week anomalies
2. Median-based level ratio with adaptive window size (4-13 weeks) depending on
   the gap between last observation and target date
3. Ratio dampening toward 1.0 for large gaps (>56 days) where recent data is
   in a different seasonal phase and the ratio becomes unreliable
4. Smooth gap-based blending with lower recent weight (max 35% vs 40%)
5. Slightly wider safety clip (2.5x max vs 2x max) to avoid over-truncation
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

    def seasonal_value(target_date, half_width=2, max_gap=14):
        """Exponentially-weighted average of weeks around target_date."""
        values = []
        weights = []
        for offset in range(-half_width, half_width + 1):
            t = target_date + timedelta(weeks=offset)
            idx = find_closest(t, max_gap=max_gap)
            if idx is not None:
                values.append(vals[idx])
                weights.append(np.exp(-abs(offset) * 0.4))
        if values:
            w = np.array(weights)
            w = w / w.sum()
            return float(np.dot(w, np.array(values)))
        return None

    # --- Seasonal references from prior years (up to 3) ---
    seasonal_refs = []
    for k in range(1, 4):
        target_k = target_end_date - timedelta(days=364 * k)
        avg = seasonal_value(target_k, half_width=2, max_gap=14)
        if avg is not None:
            seasonal_refs.append((k, avg))

    if not seasonal_refs:
        # Fallback: no seasonal reference available, use recent EW
        n_recent = min(4, n)
        decay = 0.75
        ew_w = np.array([decay ** (n_recent - 1 - i) for i in range(n_recent)])
        ew_w = ew_w / ew_w.sum()
        pred = float(np.dot(ew_w, vals[-n_recent:]))
        pred = max(0.0, pred)
        Path("working").mkdir(parents=True, exist_ok=True)
        Path("working/prediction.json").write_text(
            json.dumps({"prediction": float(pred)}) + "\n", encoding="utf-8"
        )
        return

    # --- Level ratio: compare recent observations to their prior-year counterparts ---
    # Adaptive window: shorter when gap is small (more relevant), longer when large
    if gap_days < 21:
        ratio_window = 4
    elif gap_days < 42:
        ratio_window = 6
    elif gap_days < 70:
        ratio_window = 8
    else:
        ratio_window = 13

    ratio_window = min(ratio_window, n)

    recent_vals = []
    prior_vals = []
    for i in range(ratio_window):
        idx_recent = n - 1 - i
        rd = dates[idx_recent] - timedelta(days=364)
        idx_prior = find_closest(rd, max_gap=10)
        if idx_prior is not None and vals[idx_prior] > 50:
            recent_vals.append(vals[idx_recent])
            prior_vals.append(vals[idx_prior])

    ratio = 1.0
    if len(recent_vals) >= 4 and len(prior_vals) >= 4:
        med_recent = float(np.median(recent_vals))
        med_prior = float(np.median(prior_vals))
        if med_prior > 100:
            raw_ratio = med_recent / med_prior
            ratio = float(np.clip(raw_ratio, 0.5, 2.0))
            # Dampen ratio toward 1.0 when gap is large (different seasonal phase)
            if gap_days > 84:
                ratio = 1.0 + (ratio - 1.0) * 0.4
            elif gap_days > 56:
                ratio = 1.0 + (ratio - 1.0) * 0.65

    # --- Seasonal prediction: weighted average of ratio-adjusted prior-year values ---
    weighted_seasonal = []
    weights = []
    for k, ref in seasonal_refs:
        weighted_seasonal.append(ref * ratio)
        weights.append(1.0 / k)

    w = np.array(weights)
    w = w / w.sum()
    seasonal_pred = float(np.dot(w, np.array(weighted_seasonal)))

    # --- Recent estimate (EW of last 4 weeks, most recent gets highest weight) ---
    n_recent = min(4, n)
    decay = 0.75
    ew_w = np.array([decay ** (n_recent - 1 - i) for i in range(n_recent)])
    ew_w = ew_w / ew_w.sum()
    recent_val = float(np.dot(ew_w, vals[-n_recent:]))

    # --- Adaptive blending: more recent weight when gap is small ---
    if gap_days < 14:
        w_recent = 0.35
    elif gap_days < 28:
        w_recent = 0.25
    elif gap_days < 42:
        w_recent = 0.15
    elif gap_days < 70:
        w_recent = 0.08
    else:
        w_recent = 0.0

    pred = w_recent * recent_val + (1.0 - w_recent) * seasonal_pred

    # --- Safety: clip to reasonable range ---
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