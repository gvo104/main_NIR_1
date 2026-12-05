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
[{"node_id": "n000", "status": "PASS", "mae": 6332.714285714285, "summary": "Stage 1 persistence baseline"}, {"node_id": "n001", "status": "PASS", "mae": 9298.789843337543, "summary": "Using the observation nearest to 52 weeks before target_end_date will substantially reduce MAE versus persistence because influenza admissions are strongly seasonal and the last available observatio | Seasonal naive forecast: use the observation nearest to 52 weeks before target_end_date, with exponential-weighted averaging of the 3 closest observations for robustness. This aligns the forecast to"}, {"node_id": "n003", "status": "PASS", "mae": 7971.666960185625, "summary": "Adjusting the last observation by the ratio of seasonal indices at the target week versus the last-observed week will preserve persistence's accuracy when the gap is small while correcting large ove | Seasonally-adjusted persistence via multiplicative weekly indices.\nAdjusts the last observation by the ratio of seasonal indices at the target\nweek versus the last-observed week. When the gap is sma"}, {"node_id": "n008", "status": "EXECUTION_ERROR", "mae": null, "summary": "A parametric ETS model jointly estimates the level, multiplicative seasonal components, and stochastic error in a unified state-space framework. By borrowing strength across all observations through | ETS state-space model with multiplicative 52-week seasonality for influenza\nhospital admission forecasting. Uses statsmodels ETS to jointly estimate level\nand seasonal components via Kalman filterin"}, {"node_id": "n018", "status": "PASS", "mae": 18760.4085190461, "summary": "A deterministic seasonal-index approach that computes per-week-of-year medians from available history and applies the target week's index to a recency-weighted level estimate will produce stable sea | Median-based seasonal indices with recency-weighted level for influenza\nhospital admission forecasting. Computes per-ISO-week medians of\nobservation-to-cumulative-level ratios, then applies the targ"}]
```

# Selected parent result

```json
{"mae": 18760.4085190461, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""Median-based seasonal indices with recency-weighted level for influenza
hospital admission forecasting. Computes per-ISO-week medians of
observation-to-cumulative-level ratios, then applies the target week's index
to a recency-weighted level estimate. Avoids the 52-parameter estimation
problem of ETS on short or gappy histories. Deviation from parent: replaces
the failed ETS import with the planner's seasonal-index method, which is
robust to outliers and requires no state-space convergence."""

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

    if n < 10:
        return max(0.0, float(values[-1]))

    # Extract ISO week-of-year for each observation
    iso_weeks = np.array([d.isocalendar()[1] for d in dates])

    # Compute recency-weighted level for the full series
    # w_i = decay^(n-1-i): most recent gets weight 1, older get less
    decay = 0.98
    weights = decay ** np.arange(n - 1, -1, -1)
    level = float(np.sum(weights * values) / np.sum(weights))

    # Compute cumulative levels recursively:
    # level_i = sum_{j=0}^{i} decay^(i-j) * x_j / sum_{j=0}^{i} decay^(i-j)
    levels = np.zeros(n)
    cum_wsum = 0.0
    cum_w = 0.0
    for i in range(n):
        cum_wsum = decay * cum_wsum + values[i]
        cum_w = decay * cum_w + 1.0
        levels[i] = cum_wsum / cum_w

    # Compute ratio x_i / level_i for each observation
    ratios = np.ones(n)
    mask_pos = levels > 0
    ratios[mask_pos] = values[mask_pos] / levels[mask_pos]

    # For each ISO week, compute median of ratios (require >= 2 obs)
    unique_weeks = np.unique(iso_weeks)
    week_indices = {}
    for w in unique_weeks:
        wm = iso_weeks == w
        wr = ratios[wm]
        if len(wr) >= 2:
            week_indices[int(w)] = float(np.median(wr))
        else:
            week_indices[int(w)] = 1.0

    # Target and last-observed ISO weeks
    target_week = int(target_end.isocalendar()[1])
    last_week = int(iso_weeks[-1])

    target_index = week_indices.get(target_week, 1.0)
    last_index = week_indices.get(last_week, 1.0)

    # Seasonal adjustment ratio
    if last_index > 0:
        ratio = target_index / last_index
    else:
        ratio = 1.0

    prediction = level * ratio
    prediction = max(0.0, float(prediction))

    # Ensure finite
    if not np.isfinite(prediction):
        prediction = max(0.0, float(values[-1]))

    return prediction


history = pd.read_csv("input/history.csv", parse_dates=["date"])
task = json.loads(Path("input/task.json").read_text())
prediction = float(forecast(history, task))
Path("working").mkdir(exist_ok=True)
Path("working/prediction.json").write_text(
    json.dumps({"prediction": prediction}, allow_nan=False)
)
```
