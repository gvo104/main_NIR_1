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
[{"node_id": "n000", "status": "PASS", "mae": 6332.714285714285, "summary": "Stage 1 persistence baseline"}, {"node_id": "n002", "status": "PASS", "mae": 11372.116308310204, "summary": "Averaging all historical observations that fall in the same ISO calendar week as target_end_date, with exponential recency weighting across years, will reduce MAE by capturing the seasonal pattern w | Weighted multi-year seasonal average by ISO week for influenza hospitalization forecasting.\nMatches all historical observations in the same ISO week as target_end_date, applies\nexponential recency d"}, {"node_id": "n006", "status": "EXECUTION_ERROR", "mae": null, "summary": "Using the single calendar-closest observation to (target_end_date minus 52 weeks) rather than averaging all same-ISO-week observations will reduce MAE because it selects the most contextually releva | Last-year-same-time lookup with gap-aware persistence blend for influenza forecasting.\nInstead of averaging all same-ISO-week observations (parent), selects the single calendar-closest\nobservation t"}]
```

# Selected parent result

```json
{"mae": null, "status": "ERROR", "successful_weeks": 0, "total_weeks": 35, "error_category": "execution", "error_messages": ["Traceback (most recent call last):\n  File \"/workspace/.stage0-edc2d7dac59e4592a643ceed239dd977.py\", line 81, in <module>\n    main()\n  File \"/workspace/.stage0-edc2d7dac59e4592a643ceed239dd977.py\", line 69, in main\n    prediction = float(forecast(history, task))\n                       ^^^^^^^^^^^^^^^^^^^^^^^\n  File \"/workspace/.stage0-edc2d7dac59e4592a643ceed239dd977.py\", line 33, in forecast\n    anchor_dist_days = float(diffs.loc[idx])\n                       ^^^^^^^^^^^^^^^^^^^^^\nTypeError: float() argument must be a string or a real number, not 'Timedelta'\n\nContainer exited with status 1.", "Traceback (most recent call last):\n  File \"/workspace/.stage0-69e49aba14ac458bb5e58df9a016d841.py\", line 81, in <module>\n    main()\n  File \"/workspace/.stage0-69e49aba14ac458bb5e58df9a016d841.py\", line 69, in main\n    prediction = float(forecast(history, task))\n                       ^^^^^^^^^^^^^^^^^^^^^^^\n  File \"/workspace/.stage0-69e49aba14ac458bb5e58df9a016d841.py\", line 33, in forecast\n    anchor_dist_days = float(diffs.loc[idx])\n                       ^^^^^^^^^^^^^^^^^^^^^\nTypeError: float() argument must be a string or a real number, not 'Timedelta'\n\nContainer exited with status 1.", "Traceback (most recent call last):\n  File \"/workspace/.stage0-ffcba45194f8453ba409e44d62cde57f.py\", line 81, in <module>\n    main()\n  File \"/workspace/.stage0-ffcba45194f8453ba409e44d62cde57f.py\", line 69, in main\n    prediction = float(forecast(history, task))\n                       ^^^^^^^^^^^^^^^^^^^^^^^\n  File \"/workspace/.stage0-ffcba45194f8453ba409e44d62cde57f.py\", line 33, in forecast\n    anchor_dist_days = float(diffs.loc[idx])\n                       ^^^^^^^^^^^^^^^^^^^^^\nTypeError: float() argument must be a string or a real number, not 'Timedelta'\n\nContainer exited with status 1."]}
```

# Selected parent source

```python
"""Last-year-same-time lookup with gap-aware persistence blend for influenza forecasting.
Instead of averaging all same-ISO-week observations (parent), selects the single calendar-closest
observation to target_end_date minus 52 weeks as the seasonal anchor. Blends with persistence
using a gap-dependent weight: small gaps favor persistence, large gaps favor the seasonal analog.
Adds a short-term trend adjustment when sufficient recent data exists to capture epidemic dynamics.
"""

import json
from pathlib import Path
import pandas as pd
import numpy as np


def forecast(history, task):
    target_end = pd.Timestamp(task["target_end_date"])

    # Sort by date to ensure correct ordering
    history = history.sort_values("date").reset_index(drop=True)

    last_obs_date = history["date"].iloc[-1]
    last_obs_val = float(history["admissions"].iloc[-1])

    # Gap between last observation and target
    gap_days = (target_end - last_obs_date).days

    # Anchor: 52 weeks before target
    anchor_date = target_end - pd.Timedelta(weeks=52)

    # Find closest observation to anchor_date
    diffs = (history["date"] - anchor_date).abs()
    idx = diffs.idxmin()
    last_year_val = float(history["admissions"].loc[idx])
    anchor_dist_days = float(diffs.loc[idx])

    # Seasonal forecast: use last-year value if close enough, else persistence
    if anchor_dist_days <= 28:
        seasonal_forecast = last_year_val
    else:
        seasonal_forecast = last_obs_val

    # Gap-dependent blend weight: small gap -> persistence, large gap -> seasonal
    w = min(1.0, gap_days / 28.0)

    # Base forecast
    forecast_val = (1.0 - w) * last_obs_val + w * seasonal_forecast

    # Trend adjustment: use last 4 vs preceding 4 observations
    twelve_weeks_ago = last_obs_date - pd.Timedelta(weeks=12)
    recent_count = int((history["date"] >= twelve_weeks_ago).sum())

    if len(history) >= 8 and recent_count >= 4:
        last4 = history["admissions"].iloc[-4:]
        prev4 = history["admissions"].iloc[-8:-4]
        slope = float(last4.mean() - prev4.mean())

        if abs(slope) > 0.10 * last_obs_val:
            trend_adj = w * slope * (gap_days / 7.0) * 0.5
            forecast_val += trend_adj

    # Clamp to nonnegative
    forecast_val = max(0.0, forecast_val)

    return forecast_val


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
