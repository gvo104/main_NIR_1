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

sample_id: n014. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n006-d001", "hypothesis": "Converting all date comparisons to integer day-ordinals from the start removes the class of Timedelta type errors entirely, producing the same seasonal-anchor-blend forecast with no risk of similar type mismatches.", "implementation_instructions": "1. In forecast(), after sorting history by date, convert the date column to integer ordinals: history['day'] = history['date'].dt.days (days since 1678-09-22, pandas epoch). Also compute target_day = pd.Timestamp(task['target_end_date']).days and last_obs_day = history['day'].iloc[-1].\n2. Compute gap_days = target_day - last_obs_day (plain integer).\n3. Compute anchor_day = target_day - 364 (52 weeks in days).\n4. Compute diffs = (history['day'] - anchor_day).abs() as an integer Series. Find idx = diffs.idxmin(). Set last_year_val = float(history['admissions'].loc[idx]) and anchor_dist_days = int(diffs.loc[idx]).\n5. Apply the same 28-day threshold: if anchor_dist_days <= 28 use last_year_val as seasonal_forecast, else use last_obs_val.\n6. Compute w = min(1.0, gap_days / 28.0). Base forecast = (1-w)*last_obs_val + w*seasonal_forecast.\n7. Trend adjustment: compute twelve_weeks_ago_day = last_obs_day - 84. Count recent rows where history['day'] >= twelve_weeks_ago_day. If len(history)>=8 and recent_count>=4, compute slope = mean(last 4 admissions) - mean(prev 4 admissions). If abs(slope) > 0.10*last_obs_val, add w * slope * (gap_days/7.0) * 0.5 to forecast.\n8. Clamp to max(0.0, forecast_val). Return as float.\n9. Keep main() identical to parent: read CSV with parse_dates, read task.json, call forecast, validate, write prediction.json.", "rationale": "The parent's bug stems from pandas returning Timedelta objects in subtraction results. By immediately converting the date column to integer ordinals (days since an epoch) after loading, all distance calculations become simple integer arithmetic. This is a defensive rewrite that preserves the identical modelling logic (52-week anchor, 28-day threshold, gap-weighted blend, trend adjustment) while being structurally immune to the same failure mode.", "title": "Ordinal-integer rewrite eliminating Timedelta arithmetic"}
```

# Selected parent failure

Failure category: execution.

- Traceback (most recent call last):
  File "/workspace/.stage0-edc2d7dac59e4592a643ceed239dd977.py", line 81, in <module>
    main()
  File "/workspace/.stage0-edc2d7dac59e4592a643ceed239dd977.py", line 69, in main
    prediction = float(forecast(history, task))
                       ^^^^^^^^^^^^^^^^^^^^^^^
  File "/workspace/.stage0-edc2d7dac59e4592a643ceed239dd977.py", line 33, in forecast
    anchor_dist_days = float(diffs.loc[idx])
                       ^^^^^^^^^^^^^^^^^^^^^
TypeError: float() argument must be a string or a real number, not 'Timedelta'

Container exited with status 1.
- Traceback (most recent call last):
  File "/workspace/.stage0-69e49aba14ac458bb5e58df9a016d841.py", line 81, in <module>
    main()
  File "/workspace/.stage0-69e49aba14ac458bb5e58df9a016d841.py", line 69, in main
    prediction = float(forecast(history, task))
                       ^^^^^^^^^^^^^^^^^^^^^^^
  File "/workspace/.stage0-69e49aba14ac458bb5e58df9a016d841.py", line 33, in forecast
    anchor_dist_days = float(diffs.loc[idx])
                       ^^^^^^^^^^^^^^^^^^^^^
TypeError: float() argument must be a string or a real number, not 'Timedelta'

Container exited with status 1.
- Traceback (most recent call last):
  File "/workspace/.stage0-ffcba45194f8453ba409e44d62cde57f.py", line 81, in <module>
    main()
  File "/workspace/.stage0-ffcba45194f8453ba409e44d62cde57f.py", line 69, in main
    prediction = float(forecast(history, task))
                       ^^^^^^^^^^^^^^^^^^^^^^^
  File "/workspace/.stage0-ffcba45194f8453ba409e44d62cde57f.py", line 33, in forecast
    anchor_dist_days = float(diffs.loc[idx])
                       ^^^^^^^^^^^^^^^^^^^^^
TypeError: float() argument must be a string or a real number, not 'Timedelta'

Container exited with status 1.

Repair the selected parent while preserving the required interface.

# Selected parent implementation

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
