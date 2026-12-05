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

sample_id: n047. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n023-d000", "hypothesis": "Replacing the invalid .dt.days call with the correct .days property on TimedeltaIndex will resolve the AttributeError and allow the gap-adaptive blend logic to execute, restoring the modelling approach that was designed to reduce MAE by adapting persistence weight to calendar gap size.", "implementation_instructions": "1. Read input/history.csv with parse_dates=['date'] and input/task.json as in the parent.\n2. In the forecast function, compute target_end, target_iso_week, persistence, last_date, iso week arrays, and admissions array exactly as in the parent.\n3. Find same_week_indices where hist_iso_week == target_iso_week.\n4. If same_week_indices is non-empty, compute dist_days using: (target_end - pd.DatetimeIndex(dates[same_week_indices])).days — note this calls .days directly on the TimedeltaIndex, NOT .dt.days. Wrap with np.abs() and convert to float array. Then compute dist_weeks = dist_days / 7.0, weights = np.power(0.5, dist_weeks / 52.0), and seasonal_forecast as the weighted mean of admissions[same_week_indices].\n5. If same_week_indices is empty, use the circular-distance fallback to find the closest ISO week observation.\n6. Compute gap_weeks = max(0.0, (target_end - last_date).days / 7.0).\n7. Compute w = 1.0 / (1.0 + gap_weeks / 8.0).\n8. forecast_val = w * persistence + (1.0 - w) * seasonal_forecast.\n9. Return max(0.0, float(forecast_val)).\n10. In main(), write the prediction to working/prediction.json with the same safety checks (finite, nonnegative).", "rationale": "The parent n023 failed on all 35 origins with a single AttributeError: subtracting a Timestamp from a DatetimeIndex yields a TimedeltaIndex, which has no .dt accessor. The .days property exists directly on TimedeltaIndex and returns a numpy array of integer days. This is a one-line fix that preserves the entire modelling logic (recency-weighted seasonal forecast blended with persistence via gap-adaptive weight). The ancestor n011 (damped seasonal nudge, MAE 5663) shows that persistence-anchored approaches with seasonal adjustment are competitive, and n023's design extends that by adapting the blend weight to gap size.", "title": "Minimal fix: use TimedeltaIndex.days directly instead of .dt accessor"}
```

# Selected parent failure

Failure category: execution.

- Traceback (most recent call last):
  File "/workspace/.stage0-8a82023d39154ae28d38b4a970982ea9.py", line 75, in <module>
    main()
  File "/workspace/.stage0-8a82023d39154ae28d38b4a970982ea9.py", line 63, in main
    prediction = float(forecast(history, task))
                       ^^^^^^^^^^^^^^^^^^^^^^^
  File "/workspace/.stage0-8a82023d39154ae28d38b4a970982ea9.py", line 34, in forecast
    (target_end - pd.DatetimeIndex(dates[same_week_indices])).dt.days.values
    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AttributeError: 'TimedeltaIndex' object has no attribute 'dt'

Container exited with status 1.
- Traceback (most recent call last):
  File "/workspace/.stage0-e9e263130c1b4f2db7cadd3070b3fb32.py", line 75, in <module>
    main()
  File "/workspace/.stage0-e9e263130c1b4f2db7cadd3070b3fb32.py", line 63, in main
    prediction = float(forecast(history, task))
                       ^^^^^^^^^^^^^^^^^^^^^^^
  File "/workspace/.stage0-e9e263130c1b4f2db7cadd3070b3fb32.py", line 34, in forecast
    (target_end - pd.DatetimeIndex(dates[same_week_indices])).dt.days.values
    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AttributeError: 'TimedeltaIndex' object has no attribute 'dt'

Container exited with status 1.
- Traceback (most recent call last):
  File "/workspace/.stage0-be6159471df1434dac0d0872708bbf07.py", line 75, in <module>
    main()
  File "/workspace/.stage0-be6159471df1434dac0d0872708bbf07.py", line 63, in main
    prediction = float(forecast(history, task))
                       ^^^^^^^^^^^^^^^^^^^^^^^
  File "/workspace/.stage0-be6159471df1434dac0d0872708bbf07.py", line 34, in forecast
    (target_end - pd.DatetimeIndex(dates[same_week_indices])).dt.days.values
    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AttributeError: 'TimedeltaIndex' object has no attribute 'dt'

Container exited with status 1.

Repair the selected parent while preserving the required interface.

# Selected parent implementation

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
