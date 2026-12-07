# Planning contract

You are planning directions for ONE selected parent program, not writing code.
Return only one complete JSON object with the top-level key "directions".
Return exactly K direction objects inside ONE array, separated by commas.
Each direction must contain exactly four nonempty string fields:
"title", "hypothesis", "rationale", "implementation_instructions".
Hard field limits: title at most 120 characters; each other field at most 3000 characters.

Recommended response length: for K=2, no more than approximately 6000 characters total. Aim for title <=80 characters, hypothesis <=400, rationale <=400, and implementation_instructions <=1200 per direction. For a different K, scale the total recommendation proportionally. Use concise prose and numbered implementation steps; do not pad the answer with whitespace, repeat the input, or include a research essay. Completeness and valid JSON are mandatory even when a length recommendation cannot be met.

Propose the most promising feasible alternatives given the observed evidence,
using distinct modelling mechanisms or substantive changes, not merely differently
worded versions or hyperparameter variants of the same proposal.
Do not prescribe families from a fixed menu. A major redesign is permitted.
If the parent failed, propose distinct repair approaches preserving the interface;
do not manufacture modelling differences when repairing the same execution problem.
Each direction must be independently implementable from this SAME parent.
Use only the supplied data and packages. Do not assume missing recent observations exist.
Do not output code, markdown fences, scores, probabilities or extra JSON keys.
The array order is a reveal order, not a numerical evaluation of merit.
Directions are frozen before any child is executed. Do not refer to sibling results.

Response structure example for K=2 (placeholders describe structure only and do not prescribe modelling directions):
{
  "directions": [
    {
      "title": "<short title of the first direction>",
      "hypothesis": "<first proposed mechanism and expected effect>",
      "rationale": "<evidence from the supplied parent and its own ancestor path>",
      "implementation_instructions": "<complete concise steps to implement the first direction>"
    },
    {
      "title": "<short title of the second direction>",
      "hypothesis": "<a distinct second mechanism and expected effect>",
      "rationale": "<why this alternative is promising given the supplied evidence>",
      "implementation_instructions": "<complete concise steps to implement the second direction>"
    }
  ]
}
Replace every placeholder with a concrete direction. For K other than 2, return exactly K objects. Use valid JSON escaping inside strings. Close all strings, objects, and the array; end the answer immediately after the final closing brace.

K = 2

# Task

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly US influenza hospital admissions.

The program is evaluated independently at 35 rolling forecast origins. At each origin it receives only:
- ./input/history.csv with columns date,admissions;
- ./input/task.json with issue_date, reference_date, and target_end_date.

It must write exactly one finite nonnegative numeric forecast to ./working/prediction.json as {"prediction": number}. The score is mean absolute error (MAE) over all origins; lower is better. A candidate receives no MAE unless all 35 origins succeed.

history.csv contains only observations published by issue_date. Dates are authoritative and the history can contain large seasonal gaps. The last row is not necessarily the week before target_end_date, and row offsets such as n-52 are not calendar-year lags unless dates prove that they are. Align every forecast to target_end_date from task.json and never use future observations.

The sandbox has no network or secrets. Available packages are the Python standard library, NumPy, pandas, scikit-learn, SciPy, statsmodels, XGBoost, and LightGBM. Keep execution deterministic and comfortably below 120 seconds for one origin.

# Released inputs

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

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 6332.714285714285, "summary": "Stage 1 persistence baseline"}, {"node_id": "n001", "status": "PASS", "mae": 9298.789843337543, "summary": "Using the observation nearest to 52 weeks before target_end_date will substantially reduce MAE versus persistence because influenza admissions are strongly seasonal and the last available observatio | Seasonal naive forecast: use the observation nearest to 52 weeks before target_end_date, with exponential-weighted averaging of the 3 closest observations for robustness. This aligns the forecast to"}, {"node_id": "n004", "status": "PASS", "mae": 7357.056289086504, "summary": "Fitting a 3-harmonic Fourier model (additive seasonal curve + intercept) with exponential recency weights will capture the smooth seasonal shape and recent magnitude level simultaneously, producing  | Weighted 3-harmonic Fourier regression with exponential recency decay, blended with seasonal naive. The Fourier model captures the smooth seasonal curve and recent magnitude using all available data"}, {"node_id": "n010", "status": "PASS", "mae": 8909.05166916513, "summary": "An ensemble that backtests multiple simple level-based predictors (persistence, short means, seasonal naive) on the most recent available observations and weights them inversely by their backtest MA | Backtest-weighted ensemble of local level predictors. Six simple predictors (persistence, mean_4, mean_8, median_13, seasonal_naive, ema_4) are backtested on the last K historical points. Each is we"}]
```

# Selected parent result

```json
{"mae": 8909.05166916513, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""Backtest-weighted ensemble of local level predictors. Six simple predictors (persistence, mean_4, mean_8, median_13, seasonal_naive, ema_4) are backtested on the last K historical points. Each is weighted inversely by its backtest MAE, and the final forecast is the weighted average. This adapts to the local regime at each origin without parametric assumptions about seasonal shape."""

import json
from pathlib import Path
import numpy as np
import pandas as pd


def _seasonal_naive_at(dates, values, target_date):
    """Value nearest to 52 weeks before target_date using all available data."""
    ref = target_date - pd.Timedelta(days=364)
    diffs = np.abs((dates - ref).days.values)
    if len(diffs) == 0:
        return float(values[0])
    k = min(3, len(diffs))
    top_k = np.argsort(diffs, kind="stable")[:k]
    w = np.exp(-diffs[top_k] / 14.0)
    return float(np.average(values[top_k], weights=w))


def _seasonal_naive_before(dates, values, i):
    """Seasonal naive for backtest: nearest to 52 weeks before dates[i], using data before i."""
    if i == 0:
        return float(values[0])
    ref = dates[i] - pd.Timedelta(days=364)
    sub_dates = dates[:i]
    sub_vals = values[:i]
    diffs = np.abs((sub_dates - ref).days.values)
    if len(diffs) == 0:
        return float(sub_vals[0])
    k = min(3, len(diffs))
    top_k = np.argsort(diffs, kind="stable")[:k]
    w = np.exp(-diffs[top_k] / 14.0)
    return float(np.average(sub_vals[top_k], weights=w))


def _ema_last(values, i, span=4, window=8):
    """EWM of last min(window, i) values before index i with given span."""
    start = max(0, i - window)
    sub = values[start:i]
    if len(sub) == 0:
        return float(values[0])
    s = pd.Series(sub).ewm(span=span).mean()
    return float(s.iloc[-1])


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    dates = pd.DatetimeIndex(history["date"].values)
    values = history["admissions"].values.astype(float)
    n = len(values)

    if n == 0:
        return 0.0
    if n < 4:
        return max(0.0, float(values[-1]))

    # Backtest predictors: each predicts values[i] using only data before index i
    def pred_persistence(i):
        return float(values[i - 1])

    def pred_mean_4(i):
        start = max(0, i - 4)
        return float(np.mean(values[start:i]))

    def pred_mean_8(i):
        start = max(0, i - 8)
        return float(np.mean(values[start:i]))

    def pred_median_13(i):
        start = max(0, i - 13)
        return float(np.median(values[start:i]))

    def pred_seasonal(i):
        return _seasonal_naive_before(dates, values, i)

    def pred_ema(i):
        return _ema_last(values, i, span=4, window=8)

    predictors = [
        pred_persistence,
        pred_mean_4,
        pred_mean_8,
        pred_median_13,
        pred_seasonal,
        pred_ema,
    ]

    # Backtest on last K points
    K = min(6, n - 1)
    mae = np.zeros(len(predictors))
    for j in range(K):
        i = n - 1 - j
        actual = values[i]
        for p_idx, pred_fn in enumerate(predictors):
            mae[p_idx] += abs(pred_fn(i) - actual)
    mae /= K

    # Inverse-MAE weights
    weights = 1.0 / (mae + 1.0)
    weights /= weights.sum()

    # Compute each predictor's value at the actual origin
    actual_preds = np.array(
        [
            float(values[-1]),
            float(np.mean(values[-min(4, n) :])),
            float(np.mean(values[-min(8, n) :])),
            float(np.median(values[-min(13, n) :])),
            _seasonal_naive_at(dates, values, target_end),
            _ema_last(values, n, span=4, window=8),
        ]
    )

    pred = float(np.average(actual_preds, weights=weights))
    return max(0.0, pred)


history = pd.read_csv("input/history.csv", parse_dates=["date"])
task = json.loads(Path("input/task.json").read_text())
prediction = float(forecast(history, task))
Path("working").mkdir(exist_ok=True)
Path("working/prediction.json").write_text(
    json.dumps({"prediction": prediction}, allow_nan=False)
)
```
