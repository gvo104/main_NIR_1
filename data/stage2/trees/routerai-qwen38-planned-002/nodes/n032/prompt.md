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

sample_id: n032. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n015-d001", "hypothesis": "A damped Holt-Winters model fitted to the full available history pools information from all 83-138 observations to jointly estimate level, damped trend, and 52-week seasonal component. Unlike ad-hoc methods that rely on 1-3 point estimates, the model produces a smoothed seasonal profile and a damped level projection, reducing variance in both the level and seasonal estimates. The damped trend prevents runaway extrapolation over the forecast horizon (up to 29 weeks ahead). This should yield lower MAE than point-estimate methods, particularly at moderate gaps where neither pure persistence nor pure seasonal naive is well-calibrated.", "implementation_instructions": "1. Load history.csv and task.json. Parse dates and admissions.\n2. Build a complete weekly DatetimeIndex from the first observation date to target_end_date (inclusive), at 7-day frequency.\n3. Reindex admissions onto this complete index; fill any NaN gaps using linear interpolation (method='linear', limit_direction='both').\n4. Compute steps_ahead = (target_end_date - last_observation_date).days // 7. If steps_ahead < 1, set steps_ahead = 1.\n5. Fit statsmodels.tsa.holtwinters.ExponentialSmoothing on the reindexed series with parameters: trend='add', seasonal='add', seasonal_periods=52, damped_trend=True, initialization_method='estimated'. Wrap in a try/except.\n6. If the fit succeeds and produces a finite forecast: call model.fit().forecast(steps_ahead) and take the last value as the prediction.\n7. If the fit fails (exception, NaN, or negative forecast), fall back to the last observation value (persistence).\n8. Clamp prediction to max(0, prediction).\n9. Write {\"prediction\": prediction} to working/prediction.json.\nNote: use additive seasonality for numerical stability with small samples; the flu signal is large relative to the baseline so additive captures the dominant pattern. The damped_trend=True parameter is critical to prevent over-extrapolation over long horizons.", "rationale": "All ancestor methods that attempted to model seasonality (n001, n003, n007, n015) used ad-hoc seasonal indices computed from 1-3 observations per week, which are high-variance estimators. The circular-kernel smoothing in n007 (MAE 6357) barely beat persistence, suggesting the seasonal signal extracted from so few per-week observations is close to noise. A proper state-space model (Holt-Winters) estimates the seasonal component as a smoothed function across all weeks simultaneously, borrowing strength across the entire 52-week cycle. The damped trend is important because the forecast horizon can be up to 29 weeks, during which an undamped trend would over-extrapolate. With 1.6-2.6 years of data, the model has enough observations to identify a 52-week seasonal pattern, and the damping ensures stability even when the trend is weak or noisy.", "title": "Damped Holt-Winters exponential smoothing with 52-week seasonality"}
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
