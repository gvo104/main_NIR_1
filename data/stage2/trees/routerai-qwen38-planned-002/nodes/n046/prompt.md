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

sample_id: n046. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n022-d001", "hypothesis": "Adjusting the 52-weeks-back seasonal reference by the estimated recent trend (on the log scale) will reduce MAE when the overall admission level has shifted between the reference period and the current period, because the raw seasonal naive is biased when there is a secular level change.", "implementation_instructions": "1. Load history.csv and task.json. Parse dates and values. Compute h = (target_end_date - last_date).days / 7.0. 2. Compute the seasonal reference: find the observation nearest to 52 weeks (364 days) before target_end_date. Use the same top-3 weighted average as the parent (weight = exp(-distance_days/14)). Call this S. 3. Estimate trend: take the last min(13, n) observations. Fit an OLS linear regression of log(value) on time_index (0, 1, ..., k-1). Extract the slope beta. If the fit is degenerate (all values equal or R-squared < 0), set beta = 0. 4. Compute trend-adjusted seasonal: S_adj = S * exp(beta * h). This extrapolates the recent trend forward by h weeks and applies it to the seasonal reference. 5. Compute persistence: last observation value. 6. Blend using the same confidence weights as the parent: conf_p = exp(-h/6.0), conf_s = exp(-dist_s/14.0) * exp(-h/20.0). Apply the same edge cases: if h <= 1.5, return persistence; if h > 20 and dist_s > 60, return persistence. 7. forecast = (conf_p * persistence + conf_s * S_adj) / (conf_p + conf_s). Clamp to nonnegative. Write to prediction.json.", "rationale": "The parent's seasonal predictor uses the raw observation nearest to 52 weeks back without any level correction. If admissions have been trending upward or downward over the 52 weeks between the reference and target, the seasonal naive will be systematically biased. The ancestor n004 (Fourier model) achieved 7357 by capturing a smooth seasonal curve, suggesting that level information beyond the single seasonal point is useful. The parent's horizon-aware blending (5760) is the best so far, but it still uses the unadjusted seasonal point. A log-linear trend fit on the last 13 observations gives a simple, robust estimate of the level drift that can be applied multiplicatively to the seasonal reference, correcting for level shifts without requiring a full seasonal decomposition.", "title": "Trend-corrected seasonal naive with multiplicative level adjustment"}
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
