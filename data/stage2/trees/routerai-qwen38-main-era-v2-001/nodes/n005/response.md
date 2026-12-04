

```python
"""Weighted multi-year seasonal forecasting with adaptive trend adjustment.

Improvements over parent:
1. Wider seasonal matching window (±14 days) eliminates fallback to stale recent values
2. Weighted multi-year seasonal averaging (more weight to recent years) reduces variance
3. Ratio-based trend adjustment limited to gaps ≤ 42 days where it is seasonally reliable
4. Smooth piecewise-linear blending aligned to weekly data cadence (7/14/28 day breakpoints)
5. Exponentially-weighted recent value for better responsiveness to level shifts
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
        """Return index of observation closest to target_date, or None if beyond max_gap."""
        diffs = np.array([(d - target_date).days for d in dates])
        abs_diffs = np.abs(diffs)
        idx = int(np.argmin(abs_diffs))
        if abs_diffs[idx] <= max_gap:
            return idx
        return None

    # --- Seasonal references: same week in each prior year ---
    seasonal_refs = []
    for k in range(1, 4):
        target_k = target_end_date - timedelta(days=364 * k)
        idx = find_closest(target_k, max_gap=14)
        if idx is not None:
            seasonal_refs.append((k, float(vals[idx])))

    # --- Recent estimate: exponentially weighted (half-life ~1.5 weeks) ---
    n_recent = min(4, n)
    ew_w = np.array([0.65 ** i for i in range(n_recent)])
    ew_w = ew_w / ew_w.sum()
    recent_val = float(np.dot(ew_w, vals[-n_recent:]))

    # --- Build seasonal prediction ---
    if not seasonal_refs:
        seasonal_pred = recent_val
    else:
        # Weighted average of available seasonal references (recency-weighted)
        if len(seasonal_refs) == 1:
            seasonal_base = seasonal_refs[0][1]
        elif len(seasonal_refs) == 2:
            seasonal_base = 0.7 * seasonal_refs[0][1] + 0.3 * seasonal_refs[1][1]
        else:
            seasonal_base = (0.6 * seasonal_refs[0][1]
                             + 0.3 * seasonal_refs[1][1]
                             + 0.1 * seasonal_refs[2][1])

        # Ratio-based trend adjustment (only reliable when recent data is in
        # a similar seasonal phase to the target, i.e. gap <= 42 days)
        ratio = 1.0
        if gap_days <= 42 and n >= 8:
            n_c = min(5, n)
            recent_d = dates[-n_c:]
            recent_v = vals[-n_c:]
            corr = []
            for rd in recent_d:
                rd_ly = rd - timedelta(days=364)
                idx_c = find_closest(rd_ly, max_gap=10)
                if idx_c is not None:
                    corr.append(float(vals[idx_c]))
            if len(corr) >= 3 and float(np.median(corr)) > 30:
                ratio = float(np.median(recent_v) / np.median(corr))
                ratio = float(np.clip(ratio, 0.35, 2.8))

        seasonal_pred = seasonal_base * ratio

    # --- Final blend: piecewise-linear transition aligned to weekly cadence ---
    if gap_days <= 14:
        # Last 1-2 weeks: recent data is highly informative
        pred = recent_val
    elif gap_days <= 28:
        # 2-4 weeks: transition from recent to seasonal
        w_recent = 1.0 - (gap_days - 14) / 14.0
        pred = w_recent * recent_val + (1.0 - w_recent) * seasonal_pred
    else:
        # >4 weeks: seasonal pattern dominates
        pred = seasonal_pred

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