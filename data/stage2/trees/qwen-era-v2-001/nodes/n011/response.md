

```python
"""Improved seasonal forecast with multi-anchor smoothing and weighted geometric-mean level adjustment.

Improvements over parent:
1. Multi-anchor smoothing: averages observations at 51, 52, and 53 weeks before the target
   to reduce sensitivity to exact date alignment.
2. Weighted level adjustment: uses all available observations (not just last 10) for the
   level adjustment, weighted by recency (exponential decay, half-life 26 weeks) and
   seasonal proximity to the target (circular day-of-year distance, tau 120 days).
3. Weighted geometric mean: more appropriate than median for multiplicative adjustments,
   as it works in log-space and is less sensitive to extreme ratios.
"""

import csv
import json
from pathlib import Path
from datetime import datetime, timedelta
import numpy as np

# Read inputs
with Path("input/history.csv").open(newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

with Path("input/task.json").open() as f:
    task = json.load(f)

target_end = datetime.strptime(task["target_end_date"], "%Y-%m-%d")
dates = [datetime.strptime(r["date"], "%Y-%m-%d") for r in rows]
vals = np.array([float(r["admissions"]) for r in rows])
n = len(dates)


def closest_idx(target_dt, max_days=7):
    best_i = -1
    best_d = max_days + 1
    for i, d in enumerate(dates):
        delta = abs((d - target_dt).days)
        if delta < best_d:
            best_d = delta
            best_i = i
    return best_i


# Multi-anchor seasonal value: average of 51, 52, 53 weeks before target
seasonal_vals = []
for weeks in [51, 52, 53]:
    alt_dt = target_end - timedelta(weeks=weeks)
    alt_i = closest_idx(alt_dt, max_days=7)
    if alt_i >= 0:
        seasonal_vals.append(vals[alt_i])

if not seasonal_vals:
    pred = float(vals[-1])
else:
    seasonal_val = float(np.mean(seasonal_vals))

    # Weighted geometric mean level adjustment using all valid ratios
    log_ratios = []
    weights = []
    last_date = dates[-1]
    target_doy = target_end.timetuple().tm_yday

    for i in range(n):
        ref_dt = dates[i] - timedelta(weeks=52)
        ri = closest_idx(ref_dt, max_days=7)
        if ri >= 0 and vals[ri] > 5.0 and vals[i] > 0.0:
            ratio = vals[i] / vals[ri]
            # Recency weight: exponential decay with half-life 26 weeks
            age_weeks = (last_date - dates[i]).days / 7.0
            recency_w = np.exp(-0.693 * max(0.0, age_weeks) / 26.0)
            # Seasonal proximity: circular day-of-year distance to target
            doy_i = dates[i].timetuple().tm_yday
            doy_diff = min(abs(doy_i - target_doy), 365 - abs(doy_i - target_doy))
            seasonal_w = np.exp(-doy_diff / 120.0)
            w = recency_w * seasonal_w
            if w > 1e-10:
                weights.append(w)
                log_ratios.append(np.log(ratio))

    if log_ratios:
        log_ratios = np.array(log_ratios)
        weights = np.array(weights)
        adj = float(np.exp(np.average(log_ratios, weights=weights)))
        adj = max(0.2, min(4.0, adj))
        pred = seasonal_val * adj
    else:
        pred = seasonal_val

pred = max(0.0, float(pred))
Path("working").mkdir(exist_ok=True)
with Path("working/prediction.json").open("w", encoding="utf-8") as f:
    json.dump({"prediction": pred}, f)
```