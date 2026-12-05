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

sample_id: n039. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n019-d000", "hypothesis": "Pure persistence is optimal when the last observation is within 2 weeks of the target. For larger gaps, a 3-harmonic Fourier model fitted to all available data provides a seasonally-informed estimate that outperforms a stale observation. Switching strategies at a gap threshold should reduce overall MAE below 6333.", "implementation_instructions": "1. Load input/history.csv (parse date column) and input/task.json. Extract target_end_date as a Timestamp. 2. Build a DatetimeIndex from the date column and a float array of admissions. 3. Compute gap = (target_end_date - dates[-1]).days. 4. If gap <= 14: return max(0, last_observation). 5. If gap > 14: (a) Compute t = (dates - dates[0]).days / 364.4 for each row. (b) Build a 6-column feature matrix: sin(2*pi*k*t) and cos(2*pi*k*t) for k=1,2,3. (c) Add a column of ones for the intercept (7 columns total). (d) Solve the least-squares problem using numpy.linalg.lstsq to get coefficients. (e) Build the feature row for t_target = (target_end_date - dates[0]).days / 364.4 using the same sin/cos terms. (f) Compute fourier_pred = feature_row @ coefficients. (g) If gap <= 42: prediction = 0.5 * fourier_pred + 0.5 * last_observation. If gap > 42: prediction = fourier_pred. 6. Clip prediction to [0, max(admissions) * 1.5]. 7. If prediction is not finite, return 0. 8. Write {\"prediction\": prediction} to working/prediction.json.", "rationale": "Persistence (n000, MAE 6333) outperforms all seasonal approaches, confirming that for most of the 35 origins the last observation is a strong predictor. The Fourier model (n004, MAE 7357) is second best, showing it captures useful seasonal structure. The parent (n019, MAE 8971) degrades performance by replacing the last value with a median and adding a fixed 15% seasonal blend, proving recency matters more than robustness here. A gap-based switch preserves persistence where it excels and only invokes the Fourier model when the last observation is too stale to be reliable.", "title": "Gap-thresholded persistence with Fourier seasonal fallback"}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 8970.539285714285. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""Robust median level with fixed small seasonal blend.

Uses the median of the last 4 observations as a robust base level,
blending in a fixed 15% weight on the 52-week-ago observation (when
within 7 days of ideal). This eliminates sensitivity to single-observation
spikes that plague EWM-based approaches and avoids extreme multiplicative
ratio values that caused the parent's catastrophic MAE of 23737.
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
    if n == 1:
        return max(0.0, float(values[0]))

    # Base level: median of last min(4, n) observations
    window = min(4, n)
    base_level = float(np.median(values[-window:]))

    if base_level <= 0:
        return 0.0

    # Find observation closest to target_end - 364 days (ideal seasonal date)
    target_52 = target_end - pd.Timedelta(days=364)
    diffs_52 = np.abs((dates - target_52).days).values
    idx_52 = int(np.argmin(diffs_52))
    day_diff = int(diffs_52[idx_52])

    if day_diff <= 7:
        seasonal_value = float(values[idx_52])
        prediction = 0.85 * base_level + 0.15 * seasonal_value
    else:
        prediction = base_level

    # Clip to nonnegative and finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        return 0.0

    return prediction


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
