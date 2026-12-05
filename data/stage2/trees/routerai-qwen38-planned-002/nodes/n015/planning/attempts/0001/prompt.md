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
[{"node_id": "n000", "status": "PASS", "mae": 6332.714285714285, "summary": "Stage 1 persistence baseline"}, {"node_id": "n001", "status": "PASS", "mae": 9298.789843337543, "summary": "Using the observation nearest to 52 weeks before target_end_date will substantially reduce MAE versus persistence because influenza admissions are strongly seasonal and the last available observatio | Seasonal naive forecast: use the observation nearest to 52 weeks before target_end_date, with exponential-weighted averaging of the 3 closest observations for robustness. This aligns the forecast to"}, {"node_id": "n003", "status": "PASS", "mae": 7971.666960185625, "summary": "Adjusting the last observation by the ratio of seasonal indices at the target week versus the last-observed week will preserve persistence's accuracy when the gap is small while correcting large ove | Seasonally-adjusted persistence via multiplicative weekly indices.\nAdjusts the last observation by the ratio of seasonal indices at the target\nweek versus the last-observed week. When the gap is sma"}, {"node_id": "n007", "status": "PASS", "mae": 6356.565575579101, "summary": "The parent's per-week median indices are high-variance estimators (1-3 observations per week). Circular kernel smoothing pools information from adjacent weeks, reducing variance in the seasonal rati | Circular-kernel smoothed seasonal indices for multiplicative adjustment.\nReduces variance in per-week seasonal ratio estimates by pooling information\nfrom adjacent ISO weeks via a 5-point circular k"}, {"node_id": "n015", "status": "PASS", "mae": 10691.713089766, "summary": "Replacing the single last observation with the median of the most recent 10 deseasonalized values will reduce variance in the level estimate, lowering MAE by making the forecast less sensitive to an | Robust median level from recent deseasonalized observations.\nReplaces the single last-observation level with the median of the most recent\n10 deseasonalized values, reducing variance in the level es"}]
```

# Selected parent result

```json
{"mae": 10691.713089766, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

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
