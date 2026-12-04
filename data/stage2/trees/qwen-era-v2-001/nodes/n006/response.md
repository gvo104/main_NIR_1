

```python
"""Seasonal ratio forecast for weekly influenza hospital admissions.

Improvement over parent (seasonal naive): Instead of directly matching the
target date against the same calendar week in previous years, this method
computes the historical ratio between the target's seasonal position and the
last observation's seasonal position, then applies that ratio to the most
recent value. This conditions the forecast on the current year's level,
capturing inter-annual variation in flu intensity. A direct seasonal match
is used as fallback when the ratio method has insufficient data.
"""

import csv
import json
from pathlib import Path
from datetime import datetime
import numpy as np

# Load inputs
with Path("input/history.csv").open(newline="", encoding="utf-8") as f:
    history = list(csv.DictReader(f))

with Path("input/task.json").open(encoding="utf-8") as f:
    task = json.load(f)

target_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")
dates = [datetime.strptime(r["date"], "%Y-%m-%d") for r in history]
admissions = np.array([float(r["admissions"]) for r in history])

last_date = dates[-1]
last_value = float(admissions[-1])
target_doy = target_date.timetuple().tm_yday
last_doy = last_date.timetuple().tm_yday

# Group observations by year
year_data = {}
for d, a in zip(dates, admissions):
    year_data.setdefault(d.year, []).append((d, a))


def doy_distance(d1, d2):
    """Cyclic day-of-year distance."""
    dist = abs(d1 - d2)
    return min(dist, 365 - dist)


# Method 1: Seasonal Ratio
# For each previous year, find values at last_doy and target_doy, compute ratio
ratios = []
ratio_weights = []

for year, year_obs in sorted(year_data.items()):
    if year == last_date.year:
        continue

    # Find closest observation to last_doy in this year
    best_last_val = None
    best_last_dist = float("inf")
    for d, a in year_obs:
        doy = d.timetuple().tm_yday
        dist = doy_distance(doy, last_doy)
        if dist < best_last_dist:
            best_last_dist = dist
            best_last_val = a

    # Find closest observation to target_doy in this year
    best_target_val = None
    best_target_dist = float("inf")
    for d, a in year_obs:
        doy = d.timetuple().tm_yday
        dist = doy_distance(doy, target_doy)
        if dist < best_target_dist:
            best_target_dist = dist
            best_target_val = a

    if (
        best_last_val is not None
        and best_target_val is not None
        and best_last_val > 100
        and best_last_dist <= 10
        and best_target_dist <= 10
    ):
        ratio = best_target_val / best_last_val
        years_ago = last_date.year - year
        weight = np.exp(-0.3 * years_ago)
        ratios.append(ratio)
        ratio_weights.append(weight)

# Method 2: Direct seasonal match (parent's approach)
seasonal_vals = []
seasonal_weights = []
for d, a in zip(dates, admissions):
    weeks_before = (target_date - d).days / 7.0
    for n in range(1, 5):
        expected = 52.0 * n
        if abs(weeks_before - expected) <= 1.5:
            weight = np.exp(-0.35 * n)
            seasonal_vals.append(a)
            seasonal_weights.append(weight)
            break

# Combine predictions
if ratios and last_value > 200:
    avg_ratio = np.average(ratios, weights=ratio_weights)
    pred_ratio = last_value * avg_ratio
    if seasonal_vals:
        pred_direct = np.average(seasonal_vals, weights=seasonal_weights)
        # Blend: favor ratio method; more weight when more ratio data available
        if len(ratios) >= 2:
            alpha = 0.7
        else:
            alpha = 0.55
        prediction = alpha * pred_ratio + (1.0 - alpha) * pred_direct
    else:
        prediction = pred_ratio
elif seasonal_vals:
    prediction = np.average(seasonal_vals, weights=seasonal_weights)
else:
    prediction = last_value

# Ensure valid output
prediction = max(0.0, float(prediction))
if not np.isfinite(prediction):
    prediction = last_value

Path("working/prediction.json").write_text(
    json.dumps({"prediction": prediction}) + "\n", encoding="utf-8"
)
```