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

sample_id: n041. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n020-d000", "hypothesis": "Averaging up to 3 observations within +/-7 days of the 52-week mark reduces noise in the seasonal signal, and an exponential weight with cap 0.85 (decay constant 6 weeks) shifts more aggressively toward the seasonal estimate at moderate gaps (4-16 weeks), where the parent's linear weight (gap/20, cap 0.65) under-weights the seasonal component. Expected MAE reduction of 10-20% over the parent.", "implementation_instructions": "1. Load history.csv and task.json as in the parent. 2. Compute persistence as the last observation. 3. Compute gap_weeks = (target_end_date - last_date).days / 7.0, clipped to 0. 4. Compute target_52 = target_end_date - 364 days. 5. Find all observations with |date - target_52| <= 7 days. If none exist within 7 days, expand to 14 days. If still none, fall back to pure persistence. 6. Set seasonal = mean of the selected observations (1-3 values). 7. Compute seasonal_weight = 0.85 * (1 - exp(-gap_weeks / 6.0)). 8. forecast = (1 - seasonal_weight) * persistence + seasonal_weight * seasonal. 9. Clip forecast to max(0, forecast). 10. Write to working/prediction.json as before.", "rationale": "The parent (MAE 5751) uses a single nearest observation for the seasonal signal and a linear weight capped at 0.65. Pure seasonal naive (n001, MAE 9299) is much worse than persistence (n000, MAE 6333), suggesting the single-point seasonal signal is noisy. However, the parent's 9% improvement over persistence shows the seasonal signal has value when properly weighted. The linear weight gap/20 gives only 0.25 at 5-week gap and 0.50 at 10-week gap, which may be too conservative when the last observation is clearly from a different season. An exponential weight with faster initial rise and higher cap should capture more of the seasonal signal's benefit at moderate gaps while still respecting persistence at small gaps.", "title": "Multi-point seasonal estimate with aggressive exponential gap weighting"}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 5751.857142857143. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""Gap-adaptive persistence to seasonal naive ensemble.

Blends persistence (last observation) with seasonal naive (observation
closest to target_end minus 364 days) using a weight that increases
with the calendar gap between the last observation and target_end_date.
When the gap is small, persistence dominates; when large, the seasonal
match (in the correct season) receives more weight. This avoids the
unstable multiplicative ratio of the parent while adapting to data
availability.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    dates = pd.DatetimeIndex(history["date"].values)
    values = history["admissions"].values.astype(float)
    n = len(values)

    if n == 0:
        return 0.0

    persistence = float(values[-1])

    # Gap in weeks between last observation and target
    gap_days = (target_end - dates[-1]).days
    gap_weeks = max(0.0, gap_days / 7.0)

    # Seasonal naive: observation closest to target_end - 364 days
    target_52 = target_end - pd.Timedelta(days=364)
    diffs_52 = np.abs((dates - target_52).days).values
    idx_52 = int(np.argmin(diffs_52))

    if diffs_52[idx_52] <= 14:
        seasonal = float(values[idx_52])
        # Weight increases with gap, capped at 0.65
        # At gap=1wk: 0.05, gap=5wk: 0.25, gap=10wk: 0.50, gap>=13wk: 0.65
        seasonal_weight = min(0.65, gap_weeks / 20.0)
        forecast_val = (
            1.0 - seasonal_weight
        ) * persistence + seasonal_weight * seasonal
    else:
        forecast_val = persistence

    return max(0.0, float(forecast_val))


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
