

```python
"""Seasonal naive forecast with recency weighting for weekly influenza hospital admissions.

Improvement over parent (last-value): The parent simply uses the most recent
observation, which fails when there is a large gap (up to 203 days) between the
last available observation and the target date. This program instead matches the
target date's seasonal position against observations from the same time of year
in previous years, using a recency-weighted average. This leverages the strong
annual seasonality of influenza to produce a much better point forecast.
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

# Find seasonal matches: observations approximately 52*n weeks before the target
# Allow a window of ±1.5 weeks (~10 days) to handle minor date misalignment.
seasonal_vals = []
seasonal_weights = []

for d, a in zip(dates, admissions):
    weeks_before = (target_date - d).days / 7.0
    matched = False
    for n in range(1, 5):
        expected = 52.0 * n
        if abs(weeks_before - expected) <= 1.5:
            # Recency-weighted: more recent years get higher weight
            weight = np.exp(-0.35 * n)
            seasonal_vals.append(a)
            seasonal_weights.append(weight)
            matched = True
            break  # each observation counted at most once

if seasonal_vals:
    prediction = np.average(seasonal_vals, weights=seasonal_weights)
else:
    # Fallback: no seasonal match available (e.g., very short history)
    # Use the last observation
    prediction = float(admissions[-1])

# Ensure nonnegative finite value
prediction = max(0.0, float(prediction))
if not np.isfinite(prediction):
    prediction = float(admissions[-1])

Path("working/prediction.json").write_text(
    json.dumps({"prediction": prediction}) + "\n", encoding="utf-8"
)
```