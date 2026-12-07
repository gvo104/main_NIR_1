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

sample_id: n020. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n009-d001", "hypothesis": "Dynamically weighting persistence and seasonal naive based on the calendar gap between the last observation and target_end_date will outperform both pure persistence and pure seasonal naive, because when the gap is large the seasonal match is in the correct season while persistence is in the wrong season, but when the gap is small persistence is more reliable.", "implementation_instructions": "1. Load history.csv and task.json. Parse target_end_date. 2. Compute persistence_forecast as the last observation's admissions value. 3. Compute the ideal seasonal date: target_end_date minus 364 days. Find the observation closest to this date; compute its day-difference. 4. If day-difference is 14 or less, compute seasonal_forecast as that observation's admissions. Otherwise set seasonal_forecast = None. 5. Compute gap_weeks as (target_end_date minus last observation date) in days, divided by 7. 6. If seasonal_forecast is not None: set seasonal_weight = min(0.45, gap_weeks / 40.0). This means at a 20-week gap the seasonal weight is 0.45 (capped), and at a 5-week gap it is 0.125. Set forecast = (1 - seasonal_weight) * persistence_forecast + seasonal_weight * seasonal_forecast. 7. If seasonal_forecast is None, set forecast = persistence_forecast. 8. Clip forecast to be nonnegative and finite. 9. Write to working/prediction.json as {\"prediction\": forecast}. Uses only pandas, numpy, json, pathlib.", "rationale": "Persistence (n000, MAE 6332) beats seasonal naive (n001, MAE 9298) overall, but this aggregate masks heterogeneity. When the last observation is only 1-2 weeks before target_end, persistence is nearly a direct observation and should dominate. When the last observation is 20+ weeks before target_end (up to 203 days as documented), it is in the wrong season and the 52-weeks-ago observation (if available within a tight window) is in the correct season and should receive more weight. The parent's failure (MAE 23737) comes from using a multiplicative v52/v104 ratio that is unstable; a simple additive blend of two point forecasts avoids this. The key innovation is making the blend weight a function of the data-availability gap rather than a fixed constant.", "title": "Gap-adaptive persistence to seasonal naive ensemble"}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 23737.59094633784. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""Multiplicative seasonal ratio on recent exponential level.

Hypothesis: A multiplicative seasonal index computed from the ratio of the
52-week-ago value to the 104-week-ago value, applied to a short exponential
moving average of recent observations, will outperform the parent Fourier
blend by preserving the dominant recent-level signal while adding a local,
data-driven seasonal correction that adapts to the actual seasonal shift
rather than imposing a global Fourier shape.

Implementation: Base level is EWM (span=4) of the last 8 observations.
Seasonal ratio = v52/v104 clipped to [0.4, 2.5], where v52 and v104 are
observations nearest to target_end - 364d and target_end - 728d respectively.
Reduces to pure persistence when v104 is unavailable or ratio is near 1.0.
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

    # Base level: EWM of last min(8, n) observations with span=4 (alpha=2/5)
    window = min(8, n)
    recent = pd.Series(values[-window:])
    base_level = float(recent.ewm(span=4, adjust=False).mean().iloc[-1])

    if base_level <= 0:
        return 0.0

    # Find v52: observation closest to target_end - 364 days
    target_52 = target_end - pd.Timedelta(days=364)
    diffs_52 = np.abs((dates - target_52).days).values
    idx_52 = int(np.argmin(diffs_52))

    if diffs_52[idx_52] > 21:
        seasonal_ratio = 1.0
    else:
        v52 = float(values[idx_52])

        # Find v104: observation closest to target_end - 728 days
        target_104 = target_end - pd.Timedelta(days=728)
        diffs_104 = np.abs((dates - target_104).days).values
        idx_104 = int(np.argmin(diffs_104))

        if diffs_104[idx_104] <= 21:
            v104 = float(values[idx_104])
            if v104 > 0:
                seasonal_ratio = v52 / v104
                seasonal_ratio = float(np.clip(seasonal_ratio, 0.4, 2.5))
            else:
                seasonal_ratio = 1.0
        else:
            seasonal_ratio = 1.0

    prediction = base_level * seasonal_ratio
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
