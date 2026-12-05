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
[{"node_id": "n000", "status": "PASS", "mae": 6332.714285714285, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 11372.116308310204, "summary": "Averaging all historical observations that fall in the same ISO calendar week as target_end_date, with exponential recency weighting across years, will reduce MAE by capturing the seasonal pattern w | Weighted multi-year seasonal average by ISO week for influenza hospitalization forecasting.\nMatches all historical observations in the same ISO week as target_end_date, applies\nexponential recency d"}, {"node_id": "n005", "status": "PASS", "mae": 9182.586753028163, "summary": "Separating the current epidemic level from the seasonal shape via a multiplicative ratio will reduce MAE because it adapts to the current year's intensity while still projecting to the correct point | Multiplicative seasonal ratio applied to adaptive recent level for influenza forecasting.\nSeparates epidemic level from seasonal shape by computing value/year_mean ratios per ISO year,\nthen projects"}, {"node_id": "n011", "status": "PASS", "mae": 5663.454795758414, "summary": "Anchoring to the last observation (persistence) and applying only a small damped seasonal adjustment (20% of the seasonal deviation) will beat the parent because the parent's pure seasonal component | Damped seasonal nudge anchored to last observation for influenza hospital admissions.\nUses persistence (last observation) as the base forecast and applies a 20% damped\nmultiplicative seasonal adjust"}, {"node_id": "n024", "status": "PASS", "mae": 6027.408097755339, "summary": "Estimating the short-term epidemic trend from recent observations and projecting it forward to the target date will reduce MAE because influenza admissions often change rapidly (rising or falling) o | Trend-extrapolated base with mild seasonal ratio correction for influenza admissions.\nFits a linear trend on the last up-to-8 observations, projects forward to the target date,\nand blends with persi"}]
```

# Selected parent result

```json
{"mae": 6027.408097755339, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
"""Trend-extrapolated base with mild seasonal ratio correction for influenza admissions.
Fits a linear trend on the last up-to-8 observations, projects forward to the target date,
and blends with persistence using a gap-dependent weight to avoid unreliable long-range
extrapolation. A 25%-weighted seasonal ratio adjustment handles seasonal position.
This improves on the parent's pure persistence by capturing short-term epidemic dynamics
(rising/falling) while remaining stable for large observation-to-target gaps."""

import json
from pathlib import Path
import pandas as pd
import numpy as np


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    target_iso_week = int(target_end.isocalendar().week)

    last_obs = float(history["admissions"].iloc[-1])
    last_date = history["date"].iloc[-1]

    target_offset_days = (target_end - last_date).days
    target_offset_weeks = target_offset_days / 7.0
    if target_offset_weeks < 0:
        target_offset_days = 0
        target_offset_weeks = 0.0

    # Fit linear trend on last N observations using day offsets from last obs
    N = min(len(history), 8)
    if N >= 2:
        window = history.iloc[-N:]
        dates = window["date"].values
        x = np.array([(d - last_date).days for d in dates], dtype=float)
        y = window["admissions"].values.astype(float)

        if np.std(x) > 1e-10:
            slope, intercept = np.polyfit(x, y, 1)
            trend_forecast = intercept + slope * target_offset_days
        else:
            trend_forecast = last_obs
    else:
        trend_forecast = last_obs

    # Clip negative trend to last observation
    if trend_forecast < 0:
        trend_forecast = last_obs

    # Blend trend with persistence: trust trend more when gap is small
    weight = 1.0 / (1.0 + target_offset_weeks / 4.0)
    blended = weight * trend_forecast + (1.0 - weight) * last_obs

    # Seasonal ratio correction
    iso = history["date"].dt.isocalendar()
    hist_iso_year = iso["year"].astype(int).values
    hist_iso_week = iso["week"].astype(int).values
    admissions = history["admissions"].values.astype(float)

    year_means = {}
    for yr in np.unique(hist_iso_year):
        mask = hist_iso_year == yr
        year_means[int(yr)] = admissions[mask].mean()

    seasonal_ratios = np.ones(len(history))
    for i in range(len(history)):
        ym = year_means.get(int(hist_iso_year[i]), 0.0)
        if ym > 1.0:
            seasonal_ratios[i] = admissions[i] / ym

    same_week_mask = hist_iso_week == target_iso_week
    same_week_indices = np.where(same_week_mask)[0]

    if len(same_week_indices) > 0:
        robust_ratio = float(np.median(seasonal_ratios[same_week_indices]))
    else:
        diffs = np.abs(hist_iso_week - target_iso_week)
        circular = np.minimum(diffs, 52 - diffs)
        closest_idx = int(np.argmin(circular))
        robust_ratio = float(seasonal_ratios[closest_idx])

    # Apply mild seasonal correction
    forecast_val = blended * (1.0 + 0.25 * (robust_ratio - 1.0))

    return max(0.0, float(forecast_val))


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
