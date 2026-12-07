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

sample_id: n003. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n001-d000", "hypothesis": "Adjusting the last observation by the ratio of seasonal indices at the target week versus the last-observed week will preserve persistence's accuracy when the gap is small while correcting large over/under-predictions when the gap spans different flu seasons, reducing MAE below 6332.", "implementation_instructions": "1. Load history.csv (parse date column) and task.json. Extract target_end_date as a Timestamp.\n2. Compute ISO week number (1-53) for each row's date and for target_end_date.\n3. Compute the overall median of admissions across all rows. For each ISO week number present in the data, compute the median admissions for that week, then divide by the overall median to get a multiplicative seasonal index per week number. Store as a dictionary.\n4. Set last_val = admissions of the final row. Set target_week = ISO week of target_end_date. Set last_week = ISO week of the final row's date.\n5. Retrieve seasonal_idx_target = seasonal index for target_week (if missing, use 1.0). Retrieve seasonal_idx_last = seasonal index for last_week (if missing, use 1.0).\n6. Compute adjustment = seasonal_idx_target / seasonal_idx_last. Clamp adjustment to [0.2, 5.0] to avoid extreme ratios from sparse week groups.\n7. prediction = last_val * adjustment. Clip to max(0, prediction).\n8. Write {\"prediction\": prediction} to working/prediction.json.", "rationale": "The persistence baseline (MAE 6332) outperforms the seasonal naive (MAE 9298) because in many of the 35 origins the last observation is close to the target date, making persistence nearly optimal. However, when the gap is large (up to 203 days), the last observation is from a different season and persistence fails. The seasonal naive fails overall because for early origins the 52-week reference falls outside the available history, forcing fallback to distant observations. A multiplicative seasonal adjustment bridges both regimes: when the gap is small the ratio is near 1 (reducing to persistence), and when the gap is large it corrects for the seasonal level difference.", "title": "Seasonally-adjusted persistence via multiplicative weekly indices"}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 9298.789843337543. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""Seasonal naive forecast: use the observation nearest to 52 weeks before target_end_date, with exponential-weighted averaging of the 3 closest observations for robustness. This aligns the forecast to the correct seasonal position, avoiding the large errors from persistence when the last observation falls in a different season."""

import json
from pathlib import Path
import pandas as pd
import numpy as np


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    seasonal_ref = target_end - pd.Timedelta(days=364)

    dates = pd.DatetimeIndex(history["date"].values)
    values = history["admissions"].values.astype(float)

    if len(values) == 0:
        return 0.0

    day_diffs = np.abs((dates - seasonal_ref).days).values

    # Weighted average of the k closest observations to the seasonal reference
    k = min(3, len(values))
    top_k = np.argsort(day_diffs)[:k]

    # Exponential decay weighting: closer observations get more weight
    # Half-life of ~10 days (14-day scale parameter)
    weights = np.exp(-day_diffs[top_k] / 14.0)

    prediction = np.average(values[top_k], weights=weights)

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
