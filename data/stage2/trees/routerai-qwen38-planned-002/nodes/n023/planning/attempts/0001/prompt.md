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
[{"node_id": "n000", "status": "PASS", "mae": 6332.714285714285, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 11372.116308310204, "summary": "Averaging all historical observations that fall in the same ISO calendar week as target_end_date, with exponential recency weighting across years, will reduce MAE by capturing the seasonal pattern w | Weighted multi-year seasonal average by ISO week for influenza hospitalization forecasting.\nMatches all historical observations in the same ISO week as target_end_date, applies\nexponential recency d"}, {"node_id": "n005", "status": "PASS", "mae": 9182.586753028163, "summary": "Separating the current epidemic level from the seasonal shape via a multiplicative ratio will reduce MAE because it adapts to the current year's intensity while still projecting to the correct point | Multiplicative seasonal ratio applied to adaptive recent level for influenza forecasting.\nSeparates epidemic level from seasonal shape by computing value/year_mean ratios per ISO year,\nthen projects"}, {"node_id": "n011", "status": "PASS", "mae": 5663.454795758414, "summary": "Anchoring to the last observation (persistence) and applying only a small damped seasonal adjustment (20% of the seasonal deviation) will beat the parent because the parent's pure seasonal component | Damped seasonal nudge anchored to last observation for influenza hospital admissions.\nUses persistence (last observation) as the base forecast and applies a 20% damped\nmultiplicative seasonal adjust"}, {"node_id": "n023", "status": "EXECUTION_ERROR", "mae": null, "summary": "Blending a persistence forecast with a recency-weighted seasonal forecast using weights that increase seasonal influence as the calendar gap grows will reduce MAE because it explicitly corrects the  | Gap-adaptive additive blend of persistence and recency-weighted seasonal forecast.\nWhen the last observation is close to the target (small gap), persistence dominates.\nWhen the gap is large (differe"}]
```

# Selected parent result

```json
{"mae": null, "status": "ERROR", "successful_weeks": 0, "total_weeks": 35, "error_category": "execution", "error_messages": ["Traceback (most recent call last):\n  File \"/workspace/.stage0-8a82023d39154ae28d38b4a970982ea9.py\", line 75, in <module>\n    main()\n  File \"/workspace/.stage0-8a82023d39154ae28d38b4a970982ea9.py\", line 63, in main\n    prediction = float(forecast(history, task))\n                       ^^^^^^^^^^^^^^^^^^^^^^^\n  File \"/workspace/.stage0-8a82023d39154ae28d38b4a970982ea9.py\", line 34, in forecast\n    (target_end - pd.DatetimeIndex(dates[same_week_indices])).dt.days.values\n    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\nAttributeError: 'TimedeltaIndex' object has no attribute 'dt'\n\nContainer exited with status 1.", "Traceback (most recent call last):\n  File \"/workspace/.stage0-e9e263130c1b4f2db7cadd3070b3fb32.py\", line 75, in <module>\n    main()\n  File \"/workspace/.stage0-e9e263130c1b4f2db7cadd3070b3fb32.py\", line 63, in main\n    prediction = float(forecast(history, task))\n                       ^^^^^^^^^^^^^^^^^^^^^^^\n  File \"/workspace/.stage0-e9e263130c1b4f2db7cadd3070b3fb32.py\", line 34, in forecast\n    (target_end - pd.DatetimeIndex(dates[same_week_indices])).dt.days.values\n    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\nAttributeError: 'TimedeltaIndex' object has no attribute 'dt'\n\nContainer exited with status 1.", "Traceback (most recent call last):\n  File \"/workspace/.stage0-be6159471df1434dac0d0872708bbf07.py\", line 75, in <module>\n    main()\n  File \"/workspace/.stage0-be6159471df1434dac0d0872708bbf07.py\", line 63, in main\n    prediction = float(forecast(history, task))\n                       ^^^^^^^^^^^^^^^^^^^^^^^\n  File \"/workspace/.stage0-be6159471df1434dac0d0872708bbf07.py\", line 34, in forecast\n    (target_end - pd.DatetimeIndex(dates[same_week_indices])).dt.days.values\n    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\nAttributeError: 'TimedeltaIndex' object has no attribute 'dt'\n\nContainer exited with status 1."]}
```

# Selected parent source

```python
"""Gap-adaptive additive blend of persistence and recency-weighted seasonal forecast.
When the last observation is close to the target (small gap), persistence dominates.
When the gap is large (different season), the recency-weighted seasonal level takes over.
This corrects large errors when persistence comes from a different season than the target.
"""

import json
from pathlib import Path
import pandas as pd
import numpy as np


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])
    target_iso_week = int(target_end.isocalendar().week)

    # Persistence: last observed value
    persistence = float(history["admissions"].iloc[-1])
    last_date = pd.Timestamp(history["date"].iloc[-1])

    # ISO year and week for all history rows
    iso = history["date"].dt.isocalendar()
    hist_iso_week = iso["week"].astype(int).values
    admissions = history["admissions"].values.astype(float)
    dates = history["date"].values

    # Find same-week observations
    same_week_mask = hist_iso_week == target_iso_week
    same_week_indices = np.where(same_week_mask)[0]

    if len(same_week_indices) > 0:
        # Recency-weighted average with 52-week half-life
        dist_days = np.abs(
            (target_end - pd.DatetimeIndex(dates[same_week_indices])).dt.days.values
        )
        dist_weeks = dist_days / 7.0
        weights = np.power(0.5, dist_weeks / 52.0)
        seasonal_forecast = float(
            np.sum(weights * admissions[same_week_indices]) / np.sum(weights)
        )
    else:
        # Fallback: closest ISO week by circular distance
        diffs = np.abs(hist_iso_week - target_iso_week)
        circular = np.minimum(diffs, 52 - diffs)
        closest_idx = int(np.argmin(circular))
        seasonal_forecast = float(admissions[closest_idx])

    # Gap in weeks between last observation and target
    gap_weeks = max(0.0, (target_end - last_date).days / 7.0)

    # Persistence weight: high when gap small, low when gap large
    w = 1.0 / (1.0 + gap_weeks / 8.0)

    # Additive blend
    forecast_val = w * persistence + (1.0 - w) * seasonal_forecast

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
