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

sample_id: n031. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n015-d000", "hypothesis": "When the calendar gap between the last observation and target_end_date is small (<=14 days), persistence is optimal because the last value is from the same flu-season phase. When the gap exceeds 14 days, the last observation comes from a different seasonal phase and is systematically biased; in that regime the observation nearest to 52 weeks before target provides a better anchor. Switching on gap size captures the benefit of each method in its respective regime, lowering overall MAE versus either method alone.", "implementation_instructions": "1. Load history.csv and task.json. Parse dates and admissions as before.\n2. Compute gap_days = (target_end_date - last_observation_date).days.\n3. If gap_days <= 14: set prediction = last_observation_value (persistence).\n4. If gap_days > 14:\n   a. Compute anchor_date = target_end_date - 364 days (exactly 52 weeks).\n   b. Find the row in history whose date is closest to anchor_date.\n   c. If that row's date is within 21 days of anchor_date, set prediction = that row's admissions value.\n   d. If no row is within 21 days of anchor_date, fall back to prediction = last_observation_value.\n5. Clamp prediction to max(0, prediction).\n6. Write {\"prediction\": prediction} to working/prediction.json.\nNo model fitting, no seasonal indices, no smoothing. The entire logic is a two-branch decision on gap size with a single nearest-date lookup in the large-gap branch.", "rationale": "The persistence baseline (n000, MAE 6333) outperforms every seasonal variant in the ancestor path, suggesting that for many origins the gap is small and persistence is near-optimal. However, n001 (pure seasonal naive, MAE 9299) was worse overall, which is consistent with it being harmful when the gap is small (overriding a good persistence value with a noisy same-week-last-year value) while potentially helpful when the gap is large. The parent (n015, MAE 10692) made the situation worse by using a median of 10 deseasonalized values as a level, which mixes observations from incompatible seasonal phases. A gap-based switch directly addresses the regime mismatch without introducing noisy seasonal indices.", "title": "Gap-adaptive switch between persistence and seasonal naive"}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 10691.713089766. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""Robust median level from recent deseasonalized observations.
Replaces the single last-observation level with the median of the most recent
10 deseasonalized values, reducing variance in the level estimate. The seasonal
index computation (circular kernel smoothing) is unchanged from the parent."""

import json
from pathlib import Path
import pandas as pd
import numpy as np


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    dates = pd.DatetimeIndex(history["date"].values)
    values = history["admissions"].values.astype(float)

    if len(values) == 0:
        return 0.0

    iso_weeks = dates.isocalendar().week.values.astype(int)
    target_week = int(target_end.isocalendar().week)

    overall_median = np.median(values)
    if overall_median <= 0:
        return max(0.0, float(values[-1]))

    # Map week 53 to week 1 for 52-week circular indexing
    iso_weeks_mapped = np.where(iso_weeks == 53, 1, iso_weeks)
    target_week_mapped = 1 if target_week == 53 else target_week

    # Compute raw seasonal index for each ISO week (1-52)
    raw_idx = np.full(52, np.nan)
    for wk in range(1, 53):
        mask = iso_weeks_mapped == wk
        if mask.sum() > 0:
            raw_idx[wk - 1] = float(np.median(values[mask]) / overall_median)

    # Circular kernel smoothing with renormalization over available neighbors
    kernel = np.array([0.1, 0.2, 0.4, 0.2, 0.1])
    smoothed = np.full(52, np.nan)

    for i in range(52):
        num = 0.0
        den = 0.0
        for d in range(-2, 3):
            neighbor = (i + d) % 52
            if not np.isnan(raw_idx[neighbor]):
                w = kernel[d + 2]
                num += w * raw_idx[neighbor]
                den += w
        if den > 0:
            smoothed[i] = num / den
        else:
            smoothed[i] = 1.0

    # Deseasonalize every observation
    deseasonalized = np.empty(len(values))
    for i in range(len(values)):
        wk = int(iso_weeks_mapped[i]) - 1
        idx = smoothed[wk]
        if np.isnan(idx) or idx <= 0:
            idx = 1.0
        deseasonalized[i] = values[i] / idx

    # Robust level: median of last min(10, n) deseasonalized values
    n = len(values)
    k = min(10, n)
    if n < 3:
        level = deseasonalized[-1]
    else:
        level = np.median(deseasonalized[-k:])

    # Forecast: robust level times target-week seasonal index
    idx_target = smoothed[target_week_mapped - 1]
    if np.isnan(idx_target):
        idx_target = 1.0

    prediction = float(level * idx_target)
    return max(0.0, prediction)


history = pd.read_csv("input/history.csv", parse_dates=["date"])
task = json.loads(Path("input/task.json").read_text())
prediction = float(forecast(history, task))
Path("working").mkdir(exist_ok=True)
Path("working/prediction.json").write_text(
    json.dumps({"prediction": prediction}, allow_nan=False)
)
```

# Response format

Return exactly one fenced Python code block and no prose outside it. The block must contain the complete runnable program, including imports. Begin the program with a short module docstring explaining the chosen modelling improvement.

Recommended response length: no more than 200 lines and approximately 12000 characters, including the code block. Keep the module docstring under 120 words. These are conciseness guidelines, not a reason to omit necessary logic or return an incomplete program. Prefer a compact implementation over a large experiment framework; return one candidate only.

Response structure example (interface only, not a modelling suggestion):
```python
"""Summarize the hypothesis, actual implementation, and any necessary deviations."""
import json
from pathlib import Path
import pandas as pd

def forecast(history, task):
    # Replace this placeholder with the complete chosen method.
    ...

history = pd.read_csv("input/history.csv", parse_dates=["date"])
task = json.loads(Path("input/task.json").read_text())
prediction = float(forecast(history, task))
Path("working").mkdir(exist_ok=True)
Path("working/prediction.json").write_text(json.dumps({"prediction": prediction}, allow_nan=False))
```
Your actual answer must implement forecast completely, return a finite nonnegative number, and contain no ellipsis, placeholders, omitted sections, or additional code blocks. End the answer immediately after the closing Python fence.
