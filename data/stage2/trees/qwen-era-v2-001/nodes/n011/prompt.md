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

sample_id: n011. This identifier only prevents response caching; it does not prescribe a modelling direction. Independently choose the most promising improvement to the selected parent.

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 9219.63417503435. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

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

# Response format

Return exactly one fenced Python code block and no prose outside it. The block must contain the complete runnable program, including imports. Begin the program with a short module docstring explaining the chosen modelling improvement.
