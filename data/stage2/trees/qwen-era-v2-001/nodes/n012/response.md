

```python
"""Improved seasonal forecast for weekly US influenza hospital admissions.

Improvements over parent:
1. Seasonal anchor uses a weighted window (±2 weeks) around the 52-week mark
   instead of a single point, reducing point-estimate noise.
2. Level adjustment uses up to 20 observations with exponential recency weighting
   and a weighted trimmed mean for robustness against outlier ratios.
3. Empirical Bayes shrinkage of the adjustment factor toward 1.0, calibrated by
   effective sample size, prevents over-adjustment when few ratio observations
   are available.
4. Adaptive clipping bounds based on the observed data range.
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


def closest_idx(target_dt, max_days=7):
    """Find index of observation closest to target_dt within max_days."""
    best_i = -1
    best_d = max_days + 1
    for i, d in enumerate(dates):
        delta = abs((d - target_dt).days)
        if delta < best_d:
            best_d = delta
            best_i = i
    return best_i


def window_avg(target_dt, half_weeks=2, max_days=7):
    """Weighted average of observations within ±half_weeks of target_dt.
    
    Uses inverse-distance weighting so closer observations contribute more.
    Falls back to single closest point if no observations in window.
    """
    lo = target_dt - timedelta(weeks=half_weeks)
    hi = target_dt + timedelta(weeks=half_weeks)

    idxs = []
    weights = []
    for i, d in enumerate(dates):
        if lo <= d <= hi:
            dist = abs((d - target_dt).days)
            if dist <= max_days:
                w = 1.0 / (1.0 + dist / 3.5)  # closer = higher weight
                idxs.append(i)
                weights.append(w)

    if not idxs:
        ci = closest_idx(target_dt, max_days=7)
        if ci < 0:
            return None
        return float(vals[ci])

    w = np.array(weights)
    w = w / w.sum()
    return float(np.dot(w, vals[idxs]))


# --- Step 1: Seasonal anchor (windowed) ---
anchor_dt = target_end - timedelta(weeks=52)
seasonal_val = window_avg(anchor_dt, half_weeks=2)

if seasonal_val is None or seasonal_val < 1.0:
    # No usable seasonal reference; fall back to last value
    pred = float(vals[-1])
else:
    # --- Step 2: Level adjustment via weighted ratio with shrinkage ---
    ratios = []
    ratio_weights = []
    max_ratio_obs = 20
    start = max(0, n - max_ratio_obs)

    for i in range(start, n):
        ref_dt = dates[i] - timedelta(weeks=52)
        ri = closest_idx(ref_dt, max_days=7)
        if ri >= 0 and vals[ri] > 10.0:
            r = vals[i] / vals[ri]
            # Exponential recency weight (half-life ~6 weeks)
            age = n - 1 - i  # 0 for most recent
            w = 0.93 ** age
            ratios.append(r)
            ratio_weights.append(w)

    if ratios:
        ratios = np.array(ratios)
        rw = np.array(ratio_weights)
        rw = rw / rw.sum()

        # Weighted trimmed mean: trim 10% from each end by value
        if len(ratios) >= 6:
            order = np.argsort(ratios)
            trim = max(1, int(0.1 * len(ratios)))
            kept = order[trim:len(ratios) - trim]
            adj_raw = float(np.average(ratios[kept], weights=rw[kept]))
        else:
            adj_raw = float(np.average(ratios, weights=rw))

        # Empirical Bayes shrinkage toward 1.0
        # Effective sample size accounts for weight concentration
        n_eff = 1.0 / np.sum(rw ** 2)
        k = 4.0  # shrinkage strength
        shrink = n_eff / (n_eff + k)
        adj = 1.0 + (adj_raw - 1.0) * shrink

        # Clip adjustment factor
        adj = max(0.3, min(3.0, adj))
        pred = seasonal_val * adj
    else:
        pred = seasonal_val

    # --- Step 3: Additional guard for very low seasonal anchor ---
    # If the seasonal anchor is very low (off-season), be more conservative
    if seasonal_val < 50.0:
        # Blend toward a higher floor to avoid under-predicting a rising season
        floor = max(50.0, float(np.median(vals[-10:])))
        pred = 0.7 * pred + 0.3 * floor

# --- Step 4: Final clipping ---
max_hist = float(np.max(vals))
pred = max(0.0, min(pred, max_hist * 2.0))
pred = max(0.0, float(pred))

Path("working").mkdir(exist_ok=True)
with Path("working/prediction.json").open("w", encoding="utf-8") as f:
    json.dump({"prediction": pred}, f)
```