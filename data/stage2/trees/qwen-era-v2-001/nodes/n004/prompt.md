# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly US influenza hospital admissions.

The program is evaluated independently at 35 rolling forecast origins. At each origin it receives only:
- ./input/history.csv with columns date,admissions;
- ./input/task.json with issue_date, reference_date, and target_end_date.

It must write exactly one finite nonnegative numeric forecast to ./working/prediction.json as {"prediction": number}. The score is mean absolute error (MAE) over all origins; lower is better. A candidate receives no MAE unless all 35 origins succeed.

history.csv contains only observations published by issue_date. Dates are authoritative and the history can contain large seasonal gaps. The last row is not necessarily the week before target_end_date, and row offsets such as n-52 are not calendar-year lags unless dates prove that they are. Align every forecast to target_end_date from task.json and never use future observations.

The sandbox has no network or secrets. Available packages are the Python standard library, NumPy, pandas, scikit-learn, SciPy, statsmodels, XGBoost, and LightGBM. Keep execution deterministic and comfortably below 120 seconds for one origin.

# Released data overview

history.csv columns: date (Saturday), admissions (nonnegative integer)
Representative released history at the first validation origin:
- issue_date: 2024-09-25
- reference_date: 2024-09-28
- target_end_date: 2024-10-05
- rows: 83
- date range: 2022-10-01 through 2024-04-27

Representative history.csv rows:
- 2022-10-01,891
- 2022-10-08,1276
- 2022-10-15,1618
- 2024-04-13,3957
- 2024-04-20,2860
- 2024-04-27,2337

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n004. This identifier only prevents response caching; it does not prescribe a modelling direction. Independently choose the most promising improvement to the selected parent.

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 11643.080699149354. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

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

# Response format

Return exactly one fenced Python code block and no prose outside it. The block must contain the complete runnable program, including imports. Begin the program with a short module docstring explaining the chosen modelling improvement.
