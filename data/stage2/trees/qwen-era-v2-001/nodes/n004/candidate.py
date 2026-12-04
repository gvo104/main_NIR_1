"""Improved seasonal forecast with proximity-weighted matching and adaptive short-term blending.

Improvements over parent:
1. Wider seasonal matching window (±28 days vs ±10.5 days) with proximity-based
   weighting to better handle date misalignment and ensure matches are found.
2. Adaptive blending with a short-term linear trend forecast when the gap between
   the last observation and target is small, capturing recent momentum.
3. More robust fallback handling and capping of short-term extrapolation.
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
n_obs = len(admissions)
last_val = float(admissions[-1])

gap_days = max(0, (target_date - dates[-1]).days)

# --- Seasonal forecast: find closest observation in each previous year ---
seasonal_vals = []
seasonal_weights = []

for n in range(1, 5):
    target_year = target_date.year - n
    try:
        ref_date = target_date.replace(year=target_year)
    except ValueError:
        ref_date = datetime(target_year, 2, 28)

    # Find the observation closest to ref_date (within 28 days)
    best_val = None
    best_dist = float("inf")
    for d, a in zip(dates, admissions):
        dist = abs((d - ref_date).days)
        if dist < best_dist:
            best_dist = dist
            best_val = a

    if best_val is not None and best_dist <= 28:
        recency_w = np.exp(-0.35 * n)
        proximity_w = np.exp(-best_dist / 14.0)
        weight = recency_w * proximity_w
        seasonal_vals.append(best_val)
        seasonal_weights.append(weight)

if seasonal_vals:
    seasonal_pred = float(np.average(seasonal_vals, weights=seasonal_weights))
else:
    seasonal_pred = last_val

# --- Short-term forecast: linear trend on recent observations ---
short_term_pred = last_val
recent_n = min(8, n_obs)
if recent_n >= 3:
    recent_dates = dates[-recent_n:]
    recent_vals = admissions[-recent_n:]
    gaps = [(recent_dates[i + 1] - recent_dates[i]).days for i in range(recent_n - 1)]
    if max(gaps) <= 14:
        x = np.array(
            [(recent_dates[i] - recent_dates[-1]).days for i in range(recent_n)],
            dtype=float,
        )
        if np.std(x) > 0:
            slope, intercept = np.polyfit(x, recent_vals, 1)
            # Cap extrapolation distance to avoid runaway predictions
            capped_x = min(float(gap_days), 28.0)
            short_term_pred = max(0.0, float(slope * capped_x + intercept))

# --- Adaptive blending based on gap size ---
if gap_days <= 14:
    alpha = 0.6
elif gap_days <= 28:
    alpha = 0.3
elif gap_days <= 56:
    alpha = 0.1
else:
    alpha = 0.0

prediction = alpha * short_term_pred + (1.0 - alpha) * seasonal_pred
prediction = max(0.0, float(prediction))
if not np.isfinite(prediction):
    prediction = last_val

Path("working/prediction.json").write_text(
    json.dumps({"prediction": prediction}) + "\n", encoding="utf-8"
)
