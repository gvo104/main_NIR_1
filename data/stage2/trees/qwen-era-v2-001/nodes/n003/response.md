

```python
"""Seasonal naive forecast with year-over-year level adjustment for weekly US influenza hospital admissions.

Improvement over parent (naive last-value): exploits the strong annual seasonality
of influenza by anchoring the forecast to the observation ~52 weeks before the
target date, then adjusting for any systematic level shift between the two seasons
using median ratios of recent observations to their own seasonal counterparts.
This is particularly effective when the last released observation lags the target
by many weeks (up to 203 days), where the naive last-value forecast would be from
a completely different season.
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

# --- Helper: find index of date closest to target within max_days ---
def closest_idx(target_dt, max_days=7):
    best_i = -1
    best_d = max_days + 1
    for i, d in enumerate(dates):
        delta = abs((d - target_dt).days)
        if delta < best_d:
            best_d = delta
            best_i = i
    return best_i

# --- Seasonal anchor: observation ~52 weeks before target ---
anchor_dt = target_end - timedelta(weeks=52)
ai = closest_idx(anchor_dt, max_days=7)

if ai < 0:
    # Fallback: no seasonal reference available, use last value
    pred = float(vals[-1])
else:
    seasonal_val = vals[ai]

    # --- Level adjustment via median ratio of recent obs to their seasonal counterparts ---
    ratios = []
    start = max(0, n - 10)
    for i in range(start, n):
        ref_dt = dates[i] - timedelta(weeks=52)
        ri = closest_idx(ref_dt, max_days=7)
        if ri >= 0 and vals[ri] > 5.0:
            ratios.append(vals[i] / vals[ri])

    if ratios:
        adj = float(np.median(ratios))
        adj = max(0.4, min(2.5, adj))  # clip to avoid extreme adjustments
        pred = seasonal_val * adj
    else:
        pred = seasonal_val

pred = max(0.0, float(pred))

Path("working").mkdir(exist_ok=True)
with Path("working/prediction.json").open("w", encoding="utf-8") as f:
    json.dump({"prediction": pred}, f)
```