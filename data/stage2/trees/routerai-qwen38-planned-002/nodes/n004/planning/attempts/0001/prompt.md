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
[{"node_id": "n000", "status": "PASS", "mae": 6332.714285714285, "summary": "Stage 1 persistence baseline"}, {"node_id": "n001", "status": "PASS", "mae": 9298.789843337543, "summary": "Using the observation nearest to 52 weeks before target_end_date will substantially reduce MAE versus persistence because influenza admissions are strongly seasonal and the last available observatio | Seasonal naive forecast: use the observation nearest to 52 weeks before target_end_date, with exponential-weighted averaging of the 3 closest observations for robustness. This aligns the forecast to"}, {"node_id": "n004", "status": "PASS", "mae": 7357.056289086504, "summary": "Fitting a 3-harmonic Fourier model (additive seasonal curve + intercept) with exponential recency weights will capture the smooth seasonal shape and recent magnitude level simultaneously, producing  | Weighted 3-harmonic Fourier regression with exponential recency decay, blended with seasonal naive. The Fourier model captures the smooth seasonal curve and recent magnitude using all available data"}]
```

# Selected parent result

```json
{"mae": 7357.056289086504, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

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
