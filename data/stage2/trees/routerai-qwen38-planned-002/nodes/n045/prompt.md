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

sample_id: n045. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n022-d000", "hypothesis": "Estimating a full seasonal profile (one index per week-of-year) from all available years and applying it to the recent level will reduce MAE versus the parent's single-point seasonal reference because it averages out year-to-year noise in the seasonal pattern while preserving the current magnitude.", "implementation_instructions": "1. Load history.csv and task.json. Parse dates and values. Compute h = (target_end_date - last_date).days / 7.0. 2. Compute ISO week number (1-53) for each observation date. 3. For each ISO week w, collect all observed values. Compute the seasonal index for week w as the median of those values divided by the overall median of all values. Use median for robustness to outliers. 4. Smooth the seasonal index array (length 53) using a centered 5-week moving average (circular) to reduce noise. 5. Estimate current level as the median of the last min(13, n) observations. 6. Compute raw seasonal forecast: level * seasonal_index[iso_week(target_end)] / seasonal_index[iso_week(last_date)]. 7. Compute persistence forecast: last observation value. 8. Blend: conf_p = exp(-h/6.0), conf_s = exp(-h/15.0). If h <= 1.5, return persistence. If conf_p + conf_s < 1e-6, return persistence. forecast = (conf_p * persistence + conf_s * seasonal_ratio_pred) / (conf_p + conf_s). 9. Clamp to nonnegative. Write to prediction.json.", "rationale": "The parent uses top-3 observations near 52 weeks back as its seasonal estimate, which is a noisy point estimate. The ancestor n001 (pure seasonal naive) scored 9298 MAE, far worse than persistence (6332), showing the single-point seasonal signal is unreliable. The parent improved to 5760 by blending with persistence via horizon confidence, but the seasonal component remains a weak link. A smoothed seasonal profile estimated from all available years (up to ~2.7 years of data) should be more stable. The multiplicative ratio approach also naturally separates level from seasonal shape, avoiding the bias that occurs when the 52-weeks-back level differs from the current level.", "title": "Multiplicative seasonal ratio model with smoothed seasonal profile"}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 5760.563325217418. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""Horizon-aware confidence-blended persistence and seasonal naive.
Instead of backtest-weighted ensembles (which measure 1-step skill), this
directly encodes how forecast confidence should decay with horizon.
Persistence confidence decays over ~6 weeks; seasonal confidence depends
on data proximity to the 52-week-back reference AND the horizon.
Deviation: seasonal estimate uses top-3 weighted average for robustness."""

import json
from pathlib import Path
import numpy as np
import pandas as pd


def _seasonal_pred(dates, values, target_date):
    """Weighted avg of top-3 observations nearest to 52 weeks before target_date."""
    ref = target_date - pd.Timedelta(days=364)
    diffs = np.abs((dates - ref).days.values)
    if len(diffs) == 0:
        return float(values[-1]), 90.0
    k = min(3, len(diffs))
    top_k = np.argsort(diffs, kind="stable")[:k]
    dist_s = float(diffs[top_k[0]])
    if dist_s > 90.0:
        return float(values[-1]), 90.0
    w = np.exp(-diffs[top_k] / 14.0)
    pred = float(np.average(values[top_k], weights=w))
    return pred, dist_s


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    dates = pd.DatetimeIndex(history["date"].values)
    values = history["admissions"].values.astype(float)
    n = len(values)

    if n == 0:
        return 0.0
    if n < 4:
        return max(0.0, float(values[-1]))

    # Horizon in weeks (fractional)
    h = (target_end - dates[-1]).days / 7.0

    # Persistence predictor
    persistence_pred = float(values[-1])

    # Seasonal predictor
    seasonal_pred, dist_s = _seasonal_pred(dates, values, target_end)

    # Edge cases from direction
    if h <= 1.5:
        return max(0.0, persistence_pred)
    if h > 20 and dist_s > 60:
        return max(0.0, persistence_pred)

    # Confidence weights
    conf_p = np.exp(-h / 6.0)
    conf_s = np.exp(-dist_s / 14.0) * np.exp(-h / 20.0)

    if conf_p + conf_s < 1e-6:
        return max(0.0, persistence_pred)

    forecast_val = (conf_p * persistence_pred + conf_s * seasonal_pred) / (
        conf_p + conf_s
    )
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
