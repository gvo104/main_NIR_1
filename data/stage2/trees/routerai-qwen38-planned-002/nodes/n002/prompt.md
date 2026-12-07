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

sample_id: n002. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n000-d001", "hypothesis": "Averaging all historical observations that fall in the same ISO calendar week as target_end_date, with exponential recency weighting across years, will reduce MAE by capturing the seasonal pattern while smoothing out year-to-year noise, outperforming both persistence and a single same-week-last-year lookup.", "implementation_instructions": "1. Read input/task.json to get target_end_date. 2. Read input/history.csv into (date, admissions) pairs. 3. Determine the ISO year and ISO week number of target_end_date. 4. Filter history to all rows whose date has the same ISO week number (match on ISO week only, ignore year). 5. If no matches found, fall back to the observation nearest to 52 weeks before target_end_date. 6. For each matched observation, compute its ISO year and calculate years_ago = target_iso_year - obs_iso_year. 7. Assign weight = exp(-0.5 * years_ago) to each observation (half-life roughly 1.4 years). 8. Compute the weighted average of admissions using these weights. 9. Clamp result to minimum 0. 10. Write {\"prediction\": value} to working/prediction.json as valid JSON.", "rationale": "The persistence baseline ignores seasonality entirely. A single same-week-last-year lookup is vulnerable to an anomalous year. By aggregating all available observations in the same ISO week across multiple years (history spans up to 138 rows, roughly 2.6 years), we get a more robust seasonal estimate. Exponential weighting by years-elapsed ensures recent seasons dominate while still benefiting from the extra data. This is a distinct mechanism: multi-point seasonal aggregation with decay rather than a single nearest-point lookup.", "title": "Weighted Multi-Year Seasonal Average by ISO Week"}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6332.714285714285. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""Forecast the last released weekly hospitalization count."""

import csv
import json
from pathlib import Path

history_path = Path("input/history.csv")
with history_path.open(newline="", encoding="utf-8") as file:
    history = list(csv.DictReader(file))
if not history:
    raise ValueError("history is empty")

prediction = int(history[-1]["admissions"])
Path("working/prediction.json").write_text(
    json.dumps({"prediction": prediction}) + "\n", encoding="utf-8"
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
