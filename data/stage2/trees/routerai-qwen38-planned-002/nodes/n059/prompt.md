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

sample_id: n059. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n029-d000", "hypothesis": "Replacing the invalid .dt.toordinal() call with .apply(lambda x: x.toordinal()) will eliminate the AttributeError and allow the existing 52-week seasonal anchor with gap-dependent persistence blend to execute correctly, yielding a valid MAE score.", "implementation_instructions": "1. In the forecast function, replace line 18 `history[\"day\"] = history[\"date\"].dt.toordinal()` with `history[\"day\"] = history[\"date\"].apply(lambda x: x.toordinal())`. 2. Keep all other logic unchanged: sort by date, compute gap_days, find closest observation to target-364 days, compute seasonal_forecast, blend with persistence using w=min(1,gap/28), apply optional trend adjustment, clip to nonnegative. 3. Keep main() and file I/O unchanged. 4. Ensure the output is a finite nonnegative float written to working/prediction.json.", "rationale": "The parent crashed on all 35 origins with AttributeError: 'DatetimeProperties' object has no attribute 'toordinal'. The pandas .dt accessor does not expose toordinal; however, each individual Timestamp element does have .toordinal(). The fix is a one-line change on line 18. The modeling logic (seasonal anchor at target-364d, gap-weighted blend with persistence, optional trend adjustment) is sound and was never tested because execution always failed before reaching the forecast computation.", "title": "Fix ordinal conversion via apply(lambda) on date series"}
```

# Selected parent failure

Failure category: execution.

- Traceback (most recent call last):
  File "/workspace/.stage0-669b742c174b4abb85fe25ded67a11a4.py", line 70, in <module>
    main()
  File "/workspace/.stage0-669b742c174b4abb85fe25ded67a11a4.py", line 58, in main
    prediction = float(forecast(history, task))
                       ^^^^^^^^^^^^^^^^^^^^^^^
  File "/workspace/.stage0-669b742c174b4abb85fe25ded67a11a4.py", line 18, in forecast
    history["day"] = history["date"].dt.toordinal()
                     ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AttributeError: 'DatetimeProperties' object has no attribute 'toordinal'

Container exited with status 1.
- Traceback (most recent call last):
  File "/workspace/.stage0-83d2092acf4f4cd38713c58667254750.py", line 70, in <module>
    main()
  File "/workspace/.stage0-83d2092acf4f4cd38713c58667254750.py", line 58, in main
    prediction = float(forecast(history, task))
                       ^^^^^^^^^^^^^^^^^^^^^^^
  File "/workspace/.stage0-83d2092acf4f4cd38713c58667254750.py", line 18, in forecast
    history["day"] = history["date"].dt.toordinal()
                     ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AttributeError: 'DatetimeProperties' object has no attribute 'toordinal'

Container exited with status 1.
- Traceback (most recent call last):
  File "/workspace/.stage0-186f3dae85b94992bf9241a9ec923dfd.py", line 70, in <module>
    main()
  File "/workspace/.stage0-186f3dae85b94992bf9241a9ec923dfd.py", line 58, in main
    prediction = float(forecast(history, task))
                       ^^^^^^^^^^^^^^^^^^^^^^^
  File "/workspace/.stage0-186f3dae85b94992bf9241a9ec923dfd.py", line 18, in forecast
    history["day"] = history["date"].dt.toordinal()
                     ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AttributeError: 'DatetimeProperties' object has no attribute 'toordinal'

Container exited with status 1.

Repair the selected parent while preserving the required interface.

# Selected parent implementation

```python
"""Fix ordinal bug: replace .days with .toordinal() for all date-to-integer conversions.
The parent crashed on every origin because Timestamp has no .days attribute (that exists
on Timedelta). Using .toordinal() returns the correct integer day count. The modeling
logic (52-week seasonal anchor, gap-dependent persistence blend, optional trend
adjustment) is preserved unchanged.
"""

import json
from pathlib import Path
import pandas as pd
import numpy as np


def forecast(history, task):
    target_day = pd.Timestamp(task["target_end_date"]).toordinal()

    history = history.sort_values("date").reset_index(drop=True)
    history["day"] = history["date"].dt.toordinal()

    last_obs_day = int(history["day"].iloc[-1])
    last_obs_val = float(history["admissions"].iloc[-1])

    gap_days = target_day - last_obs_day

    anchor_day = target_day - 364
    diffs = (history["day"] - anchor_day).abs()
    idx = diffs.idxmin()
    last_year_val = float(history["admissions"].loc[idx])
    anchor_dist_days = int(diffs.loc[idx])

    if anchor_dist_days <= 28:
        seasonal_forecast = last_year_val
    else:
        seasonal_forecast = last_obs_val

    w = min(1.0, gap_days / 28.0)
    forecast_val = (1.0 - w) * last_obs_val + w * seasonal_forecast

    twelve_weeks_ago_day = last_obs_day - 84
    recent_count = int((history["day"] >= twelve_weeks_ago_day).sum())

    if len(history) >= 8 and recent_count >= 4:
        last4 = history["admissions"].iloc[-4:]
        prev4 = history["admissions"].iloc[-8:-4]
        slope = float(last4.mean() - prev4.mean())

        if abs(slope) > 0.10 * last_obs_val:
            trend_adj = w * slope * (gap_days / 7.0) * 0.5
            forecast_val += trend_adj

    forecast_val = max(0.0, forecast_val)
    return float(forecast_val)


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
