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

sample_id: n007. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n003-d000", "hypothesis": "The parent's per-week median indices are high-variance estimators (1-3 observations per week). Circular kernel smoothing pools information from adjacent weeks, reducing variance in the seasonal ratio and yielding a more reliable multiplicative adjustment that should lower MAE below both the parent and persistence.", "implementation_instructions": "1. Parse input/history.csv (columns date, admissions) and input/task.json (target_end_date). 2. Build a DatetimeIndex from the date column and extract values as float array. 3. Compute ISO week numbers for all observations and for target_end_date. 4. Compute overall_median = median of all values. If overall_median <= 0, return max(0, last_value). 5. Compute raw seasonal index for each ISO week w (1-53): raw_idx[w] = median(values where iso_week == w) / overall_median. For weeks with no observations, set raw_idx[w] = NaN. 6. Apply circular kernel smoothing: for each week w, smoothed[w] = sum over d in {-2,-1,0,1,2} of raw_idx[((w-1+d) mod 52)+1] * kernel[d], where kernel = [0.1, 0.2, 0.4, 0.2, 0.1]. If any raw_idx in the window is NaN, renormalize weights over available neighbors. 7. Retrieve smoothed_idx_target = smoothed[target_week] and smoothed_idx_last = smoothed[last_week]. 8. Compute adjustment = smoothed_idx_target / smoothed_idx_last. If smoothed_idx_last <= 0, set it to 1.0. 9. Clamp adjustment to [0.3, 3.0]. 10. prediction = last_value * adjustment. 11. Return max(0.0, prediction). 12. Write result to working/prediction.json.", "rationale": "Persistence (n000, MAE 6333) beats the parent (n003, MAE 7972), indicating the seasonal ratio introduces net error. With 83-138 rows over ~2 years, each ISO week has at most 2-3 observations, making the raw median index extremely noisy. The noisy ratio amplifies errors rather than correcting them. Circular smoothing over a 5-week window reduces variance by a factor of roughly 3-5 while introducing only mild bias, which should make the seasonal correction net-beneficial again.", "title": "Circular-kernel smoothed seasonal indices for multiplicative adjustment"}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 7971.666960185625. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""Seasonally-adjusted persistence via multiplicative weekly indices.
Adjusts the last observation by the ratio of seasonal indices at the target
week versus the last-observed week. When the gap is small the ratio is near 1
(reducing to persistence); when the gap spans different flu seasons it corrects
for the seasonal level difference. Uses median-based seasonal indices per ISO
week number, clamped to [0.2, 5.0] to avoid extreme ratios from sparse groups."""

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

    # ISO week numbers for each observation and for target
    iso_weeks = dates.isocalendar().week.values.astype(int)
    target_week = int(target_end.isocalendar().week)

    # Overall median as baseline for seasonal indices
    overall_median = np.median(values)
    if overall_median <= 0:
        return max(0.0, float(values[-1]))

    # Build seasonal index dictionary: median per ISO week / overall median
    seasonal_idx = {}
    for wk in range(1, 54):
        mask = iso_weeks == wk
        if mask.sum() > 0:
            seasonal_idx[wk] = float(np.median(values[mask]) / overall_median)

    # Last observation and its ISO week
    last_val = float(values[-1])
    last_week = int(iso_weeks[-1])

    # Retrieve seasonal indices (default 1.0 if week not observed)
    idx_target = seasonal_idx.get(target_week, 1.0)
    idx_last = seasonal_idx.get(last_week, 1.0)

    # Guard against zero division
    if idx_last <= 0:
        idx_last = 1.0

    # Multiplicative adjustment, clamped to avoid extremes
    adjustment = idx_target / idx_last
    adjustment = float(np.clip(adjustment, 0.2, 5.0))

    prediction = last_val * adjustment
    return max(0.0, float(prediction))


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
