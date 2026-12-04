

```python
"""Seasonal forecast with ratio adjustment and recency blending for weekly influenza hospital admissions.

Improvements over parent (seasonal naive with recency weighting):
1. Uses 52.1775 weeks (365.25/7) for accurate seasonal alignment
2. Gaussian kernel weighting for seasonal matches (softer than hard cutoff)
3. Ratio adjustment: scales seasonal forecast by the ratio of recent levels
   to the same period last year, capturing year-to-year intensity variation
4. When the gap between last observation and target is small, blends with
   a short-term linear trend for better accuracy
"""

import csv
import json
from pathlib import Path
from datetime import datetime, timedelta
import numpy as np

# Load inputs
with Path("input/history.csv").open(newline="", encoding="utf-8") as f:
    history = list(csv.DictReader(f))

with Path("input/task.json").open(encoding="utf-8") as f:
    task = json.load(f)

target_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

dates = [datetime.strptime(r["date"], "%Y-%m-%d") for r in history]
admissions = np.array([float(r["admissions"]) for r in history])
n = len(dates)
last_date = dates[-1]
gap_days = (target_date - last_date).days
gap_weeks = gap_days / 7.0

# === 1. Seasonal forecast with Gaussian weighting ===
seasonal_vals = []
seasonal_weights = []

for i, (d, a) in enumerate(zip(dates, admissions)):
    weeks_before = (target_date - d).days / 7.0
    for k in range(1, 5):
        expected = 52.1775 * k
        diff = abs(weeks_before - expected)
        if diff <= 3.0:
            weight = np.exp(-0.3 * k) * np.exp(-0.5 * diff**2)
            seasonal_vals.append(a)
            seasonal_weights.append(weight)
            break

if seasonal_vals:
    seasonal_forecast = np.average(seasonal_vals, weights=seasonal_weights)
else:
    seasonal_forecast = float(admissions[-1])

# === 2. Ratio adjustment ===
# Compare recent average to same period last year to capture
# year-to-year variation in flu season intensity
recent_count = min(3, n)
recent_avg = np.mean(admissions[-recent_count:])

target_last_year = last_date - timedelta(days=365)
last_year_matches = [a for d, a in zip(dates, admissions) if abs((d - target_last_year).days) <= 10]

if last_year_matches and np.mean(last_year_matches) > 50:
    last_year_avg = np.mean(last_year_matches)
    ratio = recent_avg / last_year_avg
    ratio = np.clip(ratio, 0.2, 5.0)
    # Damp the ratio to be conservative (only apply 60% of the adjustment)
    damped_ratio = 1.0 + 0.6 * (ratio - 1.0)
else:
    damped_ratio = 1.0

adjusted_forecast = seasonal_forecast * damped_ratio

# === 3. Blend with recent trend for small gaps ===
if gap_weeks <= 3:
    if n >= 3:
        m = min(4, n)
        recent = admissions[-m:]
        x = np.arange(m, dtype=float)
        slope, intercept = np.polyfit(x, recent, 1)
        trend_forecast = intercept + slope * (m - 1 + gap_weeks)
        trend_forecast = max(0.0, trend_forecast)
    else:
        trend_forecast = float(admissions[-1])

    # Blend: weight on trend increases as gap decreases
    alpha = max(0.0, 1.0 - gap_weeks / 4.0)
    forecast = alpha * trend_forecast + (1.0 - alpha) * adjusted_forecast
else:
    forecast = adjusted_forecast

# === 4. Final checks ===
forecast = max(0.0, float(forecast))
if not np.isfinite(forecast):
    forecast = float(admissions[-1])

Path("working/prediction.json").write_text(
    json.dumps({"prediction": forecast}) + "\n", encoding="utf-8"
)
```