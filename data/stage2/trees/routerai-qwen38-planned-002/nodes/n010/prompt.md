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

sample_id: n010. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n004-d001", "hypothesis": "An ensemble that backtests multiple simple level-based predictors (persistence, short means, seasonal naive) on the most recent available observations and weights them inversely by their backtest MAE will outperform the parent because it adapts the forecast strategy to the local regime of the series at each origin, automatically down-weighting predictors that are currently performing poorly.", "implementation_instructions": "1. Load history.csv and task.json. Parse dates and admissions. 2. Define candidate predictors as functions of the history array: (a) persistence: last value; (b) mean_4: mean of last min(4, n) values; (c) mean_8: mean of last min(8, n) values; (d) median_13: median of last min(13, n) values; (e) seasonal_naive: value nearest to 52 weeks before target_end_date (same logic as parent); (f) ema_4: exponential weighted mean of last 8 values with span=4. 3. Backtest: for each of the last K=min(6, n-1) historical points, treat it as a pseudo-target and compute each predictor's value using only data before that point. Record the absolute error for each predictor across these K backtest points. 4. Compute backtest MAE for each predictor. 5. Assign weights: w_i = 1 / (mae_i + 1.0) for each predictor i, then normalize so weights sum to 1. 6. Compute the final prediction as the weighted average of each predictor's value at the actual origin (using all available data up to the last observation, predicting for target_end_date). 7. For seasonal_naive in the ensemble, use the same 52-week lookup as the parent. 8. Clamp final prediction to max(0, value). 9. Write to working/prediction.json. 10. If n < 4, fall back to persistence only. Ensure all computations are deterministic with no randomness.", "rationale": "The parent uses a fixed 0.6/0.4 blend of Fourier and seasonal naive, but the persistence baseline (MAE 6333) already beats this fixed blend (MAE 7357). This suggests the optimal weights vary across origins depending on how recent the data is and how strong the seasonal signal is locally. A backtest-weighted ensemble can discover these local optima without any parametric assumptions about the seasonal shape. The backtest uses only already-available data (no lookahead), making it valid at each origin.", "title": "Backtest-weighted ensemble of local level predictors"}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 7357.056289086504. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""Weighted 3-harmonic Fourier regression with exponential recency decay, blended with seasonal naive. The Fourier model captures the smooth seasonal curve and recent magnitude using all available data, while the seasonal naive provides a local anchor at the 52-week reference. Blending (0.6/0.4) improves accuracy over either alone, especially at origins where the 52-week reference is imprecise or the seasonal shape deviates from a single-point lookup."""

import json
from pathlib import Path
import numpy as np
import pandas as pd


def _doy(ts):
    """Continuous day-of-year in [0, 365.25)."""
    year_start = ts.replace(month=1, day=1)
    return (ts - year_start).days


def _build_X(doy, n_harmonics):
    """Fourier design matrix: [1, sin, cos, sin(2x), cos(2x), ...]."""
    n = len(doy)
    X = np.ones((n, 1 + 2 * n_harmonics))
    for k in range(1, n_harmonics + 1):
        X[:, 2 * k - 1] = np.sin(2 * np.pi * k * doy / 365.25)
        X[:, 2 * k] = np.cos(2 * np.pi * k * doy / 365.25)
    return X


def _fourier_pred(history, task, n_harmonics=3, half_life=182.0):
    target_end = pd.Timestamp(task["target_end_date"])
    issue_date = pd.Timestamp(task["issue_date"])
    dates = pd.DatetimeIndex(history["date"].values)
    values = history["admissions"].values.astype(float)

    if len(values) == 0:
        return 0.0

    doy_obs = np.array([_doy(d) for d in dates], dtype=float)
    doy_target = float(_doy(target_end))

    X = _build_X(doy_obs, n_harmonics)
    x_t = _build_X(np.array([doy_target]), n_harmonics)[0]

    # Exponential recency weights based on age relative to issue_date
    ages = (issue_date - dates).days.values.astype(float)
    ages = np.maximum(ages, 0.0)
    w = np.exp(-ages / half_life)
    w = w / w.sum()

    # Weighted least squares with tiny ridge for stability
    WX = X * w[:, None]
    A = X.T @ WX + 1e-8 * np.eye(X.shape[1])
    b = X.T @ (w * values)
    beta = np.linalg.solve(A, b)

    return max(0.0, float(x_t @ beta))


def _seasonal_naive(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    seasonal_ref = target_end - pd.Timedelta(days=364)
    dates = pd.DatetimeIndex(history["date"].values)
    values = history["admissions"].values.astype(float)

    if len(values) == 0:
        return 0.0

    day_diffs = np.abs((dates - seasonal_ref).days).values
    k = min(3, len(values))
    top_k = np.argsort(day_diffs)[:k]
    w = np.exp(-day_diffs[top_k] / 14.0)
    return max(0.0, float(np.average(values[top_k], weights=w)))


def forecast(history, task):
    f_pred = _fourier_pred(history, task)
    s_pred = _seasonal_naive(history, task)
    # Blend: Fourier provides smooth seasonal shape + recent level;
    # seasonal naive anchors to the exact 52-week reference point.
    pred = 0.60 * f_pred + 0.40 * s_pred
    return max(0.0, float(pred))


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
