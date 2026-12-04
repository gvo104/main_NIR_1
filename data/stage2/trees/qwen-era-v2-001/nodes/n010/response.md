

```python
"""Seasonal naive forecast with Gaussian-weighted level adjustment for weekly US influenza hospital admissions.

Improvement over parent: (1) Uses a Gaussian-weighted median of ALL available year-over-year
ratios, with weights based on circular day-of-year proximity to the target date, so that
ratios computed at the same seasonal position as the target dominate the level adjustment.
(2) Smooths the seasonal anchor by averaging values at 51, 52, and 53 weeks before the target
to reduce single-week noise. (3) Uses a slightly wider adaptive clip range.
"""

import csv
import json
from pathlib import Path
from datetime import datetime, timedelta
import numpy as np

# --- Read inputs ---
with Path("input/history.csv").open(newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

with Path("input/task.json").open() as f:
    task = json.load(f)

target_end = datetime.strptime(task["target_end_date"], "%Y-%m-%d")
dates = [datetime.strptime(r["date"], "%Y-%m-%d") for r in rows]
vals = np.array([float(r["admissions"]) for r in rows])
n = len(dates)


def find_closest(target_dt, max_days=14):
    """Find index of date closest to target_dt within max_days."""
    best_i = -1
    best_d = max_days + 1
    for i, d in enumerate(dates):
        delta = abs((d - target_dt).days)
        if delta < best_d:
            best_d = delta
            best_i = i
    return best_i


def weighted_median(values, weights):
    """Compute weighted median of values with corresponding weights."""
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    order = np.argsort(values)
    sorted_vals = values[order]
    sorted_weights = weights[order]
    cum_weights = np.cumsum(sorted_weights)
    half = cum_weights[-1] / 2.0
    idx = int(np.searchsorted(cum_weights, half))
    idx = min(idx, len(sorted_vals) - 1)
    return float(sorted_vals[idx])


# --- Seasonal anchor: smooth average of values near 52 weeks before target ---
anchor_candidates = []
for lag_weeks in (51, 52, 53):
    anchor_dt = target_end - timedelta(weeks=lag_weeks)
    ai = find_closest(anchor_dt, max_days=7)
    if ai >= 0:
        anchor_candidates.append(vals[ai])

if not anchor_candidates:
    # Fallback: no seasonal reference available
    pred = float(vals[-1])
else:
    seasonal_val = float(np.mean(anchor_candidates))

    # --- Level adjustment via Gaussian-weighted median of YoY ratios ---
    ratios = []
    weights = []
    target_doy = target_end.timetuple().tm_yday
    sigma = 35.0  # days; controls seasonal proximity decay

    for i in range(n):
        ref_dt = dates[i] - timedelta(weeks=52)
        ri = find_closest(ref_dt, max_days=7)
        if ri >= 0 and vals[ri] > 5.0:
            ratio = vals[i] / vals[ri]
            # Circular day-of-year distance
            doy_i = dates[i].timetuple().tm_yday
            dist = min(abs(doy_i - target_doy), 365 - abs(doy_i - target_doy))
            w = float(np.exp(-(dist ** 2) / (2.0 * sigma ** 2)))
            ratios.append(ratio)
            weights.append(w)

    if ratios:
        adj = weighted_median(ratios, weights)
        # Adaptive clip: wider when more data supports the estimate
        n_ratios = len(ratios)
        lo = max(0.25, 0.5 - 0.02 * n_ratios)
        hi = min(3.5, 2.0 + 0.05 * n_ratios)
        adj = max(lo, min(hi, adj))
        pred = seasonal_val * adj
    else:
        pred = seasonal_val

pred = max(0.0, float(pred))

Path("working").mkdir(exist_ok=True)
with Path("working/prediction.json").open("w", encoding="utf-8") as f:
    json.dump({"prediction": pred}, f)
```