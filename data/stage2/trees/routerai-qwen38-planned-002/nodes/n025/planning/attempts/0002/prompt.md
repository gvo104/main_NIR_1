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
[{"node_id": "n000", "status": "PASS", "mae": 6332.714285714285, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 11372.116308310204, "summary": "Averaging all historical observations that fall in the same ISO calendar week as target_end_date, with exponential recency weighting across years, will reduce MAE by capturing the seasonal pattern w | Weighted multi-year seasonal average by ISO week for influenza hospitalization forecasting.\nMatches all historical observations in the same ISO week as target_end_date, applies\nexponential recency d"}, {"node_id": "n005", "status": "PASS", "mae": 9182.586753028163, "summary": "Separating the current epidemic level from the seasonal shape via a multiplicative ratio will reduce MAE because it adapts to the current year's intensity while still projecting to the correct point | Multiplicative seasonal ratio applied to adaptive recent level for influenza forecasting.\nSeparates epidemic level from seasonal shape by computing value/year_mean ratios per ISO year,\nthen projects"}, {"node_id": "n012", "status": "PASS", "mae": 11743.917858149478, "summary": "Estimating a current level via exponential weighting (half-life 4 weeks) and projecting a damped short-term trend to the target date will outperform the parent by capturing recent directional moveme | Exponentially weighted level with damped short-term trend for influenza forecasting.\nEstimates current level via exponential weighting (half-life 4 weeks), captures recent\ndirectional movement via l"}, {"node_id": "n025", "status": "PASS", "mae": 6260.0, "summary": "For origins with large publication gaps, the last observation is from a different seasonal context. Blending with the median of the last 52 observations (a robust typical level) will reduce error fo | Gap-adaptive blend of persistence and seasonal reference for influenza forecasting.\nFor small publication gaps (≤2 weeks), uses pure persistence (last observation).\nFor large gaps, blends toward a s"}]
```

# Selected parent result

```json
{"mae": 6260.0, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""Gap-adaptive blend of persistence and seasonal reference for influenza forecasting.
For small publication gaps (≤2 weeks), uses pure persistence (last observation).
For large gaps, blends toward a seasonally-aware reference: the median of observations
from approximately the same calendar period one year before the target date. Falls back
to the 52-week median if no same-season observations exist. The blend weight decreases
linearly with gap size, clamped at 0.3 for gaps ≥20 weeks. This avoids the trend
extrapolation instability that hurt the parent (MAE 11744 vs persistence MAE 6332)."""

import json
from pathlib import Path
import numpy as np
import pandas as pd


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    last_obs_date = history["date"].iloc[-1]
    gap_weeks = max(0.0, min(52.0, (target_end - last_obs_date).days / 7.0))

    x = history["admissions"].values.astype(float)
    n = len(x)
    dates = history["date"]
    last_obs = float(x[-1])

    # Robust typical level: median of last 52 observations
    recent_median = float(np.median(x[-min(52, n) :]))

    # Seasonal reference: observations near the same calendar period last year
    target_last_year = target_end - pd.Timedelta(days=364)
    date_diffs = (dates - target_last_year).dt.days.abs()
    seasonal_mask = (date_diffs <= 21).values
    if int(np.sum(seasonal_mask)) >= 2:
        seasonal_ref = float(np.median(x[seasonal_mask]))
    else:
        seasonal_ref = recent_median

    # Gap-dependent blend weight on last observation
    if gap_weeks <= 2.0:
        w = 1.0
    elif gap_weeks >= 20.0:
        w = 0.3
    else:
        w = 1.0 - 0.7 * (gap_weeks - 2.0) / 18.0

    prediction = w * last_obs + (1.0 - w) * seasonal_ref
    return max(0.0, float(prediction))


def main():
    history = pd.read_csv("input/history.csv", parse_dates=["date"])
    task = json.loads(Path("input/task.json").read_text())
    prediction = float(forecast(history, task))

    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    Path("working").mkdir(exist_ok=True)
    Path("working/prediction.json").write_text(
        json.dumps({"prediction": prediction}, allow_nan=False)
    )


if __name__ == "__main__":
    main()
```
