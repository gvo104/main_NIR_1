# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Illinois influenza hospital admissions.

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
- 2022-10-01,10
- 2022-10-08,12
- 2022-10-15,28
- 2024-04-13,186
- 2024-04-20,122
- 2024-04-27,86

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n085. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n041-d001", "hypothesis": "Converting the date column to numpy datetime64[ns] and extracting the underlying int64 nanosecond values avoids all pandas .dt accessor pitfalls. All window arithmetic (target_ord - 365, ±14-day window) is then done in integer nanosecond space. The forecast logic and output are identical to the parent's intent, but the date conversion is bulletproof across pandas versions.", "implementation_instructions": "1. Load task.json; target_ns = pd.Timestamp(task['target_end_date']).value (int64 nanoseconds since epoch). 2. Load history.csv, parse dates, sort. 3. date_ns = df['date'].values.astype('int64') (nanoseconds since epoch). 4. If series empty, prediction=0. 5. lag_ns = target_ns - int(date_ns[-1]); lag_days = lag_ns // (86400 * 10**9). 6. If lag_days <= 30: prediction = float(series[-1]). 7. Else: ONE_YEAR_NS = 365 * 86400 * 10**9; analogue_ns = target_ns - ONE_YEAR_NS; WINDOW_NS = 14 * 86400 * 10**9; diff = np.abs(date_ns - analogue_ns); window_mask = diff <= WINDOW_NS; if window_mask.sum() >= 1: prediction = float(series[window_mask].mean()); else: prediction = float(series[np.argmin(diff)]). 8. Clamp nonnegative, finite. 9. Write prediction.json. Fallback: empty history gives 0; no-observations-in-window falls back to nearest single point. Deterministic, no randomness, well under 120s.", "rationale": "The parent's stated motivation for using integer ordinals was to avoid TimedeltaIndex API risks. Using np.int64 nanoseconds achieves the same goal with a simpler conversion path (df['date'].values.astype('int64')) that is guaranteed to work on any pandas version that supports to_datetime.", "title": "Fix ordinal via numpy datetime64 int64", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2024-04-20"], "expected": "lag_days = 203 > 30, so the long-lag branch fires. analogue = 2024-11-16 minus 365 days = 2023-11-17. Observation 2023-11-18 (value 72) is within the ±14-day window, so it is included in the mean. Prediction equals the mean of all history rows within ±14 days of 2023-11-17."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 216}, {"date": "2024-03-30", "admissions": 204}, {"date": "2024-04-06", "admissions": 182}, {"date": "2024-04-13", "admissions": 186}, {"date": "2024-04-20", "admissions": 122}, {"date": "2024-04-27", "admissions": 86}], "calendar_rows": [{"date": "2023-11-18", "admissions": 72}, {"date": "2023-04-29", "admissions": 19}]}
```

# Selected parent failure

Failure category: execution.

- Traceback (most recent call last):
  File "/workspace/.stage0-c12df691c9554e50babe239f9b4a54bd.py", line 82, in <module>
    main()
  File "/workspace/.stage0-c12df691c9554e50babe239f9b4a54bd.py", line 41, in main
    day_ord = df["date"].dt.toordinal().values.astype(np.int64)
              ^^^^^^^^^^^^^^^^^^^^^^^
AttributeError: 'DatetimeProperties' object has no attribute 'toordinal'

Container exited with status 1.
- Traceback (most recent call last):
  File "/workspace/.stage0-819abc056261400098a1c94bc66b1694.py", line 82, in <module>
    main()
  File "/workspace/.stage0-819abc056261400098a1c94bc66b1694.py", line 41, in main
    day_ord = df["date"].dt.toordinal().values.astype(np.int64)
              ^^^^^^^^^^^^^^^^^^^^^^^
AttributeError: 'DatetimeProperties' object has no attribute 'toordinal'

Container exited with status 1.
- Traceback (most recent call last):
  File "/workspace/.stage0-53d263ba21344c2bbb78a1bb9aff1991.py", line 82, in <module>
    main()
  File "/workspace/.stage0-53d263ba21344c2bbb78a1bb9aff1991.py", line 41, in main
    day_ord = df["date"].dt.toordinal().values.astype(np.int64)
              ^^^^^^^^^^^^^^^^^^^^^^^
AttributeError: 'DatetimeProperties' object has no attribute 'toordinal'

Container exited with status 1.

Repair the selected parent while preserving the required interface.

# Selected parent implementation

```python
"""
Windowed annual analogue for long-lag, persistence for short-lag.

Mechanism:
- Compute lag_days = target_end_date.toordinal() - last_obs_date.toordinal()
- If lag_days <= 30: use persistence (last observation value) since recent momentum
  is the best signal when we're close to the target date.
- If lag_days > 30: use a windowed annual analogue:
  (a) Compute analogue_ord = target_ord - 365.
  (b) Find all observations within ±14 days of analogue_ord (using integer abs).
  (c) If at least one observation exists in the window, prediction = mean of those values.
  (d) If no observations in the window, fall back to the single nearest observation
      to analogue_ord.
  (e) If history is empty: prediction = 0.

Deviations from parent: Replaced TimedeltaIndex arithmetic with integer day-ordinal
arithmetic to avoid the AttributeError on TimedeltaIndex.abs() across pandas versions.
The numeric output is identical to the parent's intended logic.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Load task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.to_datetime(task["target_end_date"])
    target_ord = target_end_date.toordinal()

    # Load history
    df = pd.read_csv("./input/history.csv")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Convert dates to integer day-ordinals
    day_ord = df["date"].dt.toordinal().values.astype(np.int64)
    series = df["admissions"].values.astype(float)

    # Fallback: empty series
    if len(series) == 0:
        prediction = 0.0
    else:
        last_ord = int(day_ord[-1])
        lag_days = target_ord - last_ord

        if lag_days <= 30:
            # Short-lag: persistence (last observation captures recent momentum)
            prediction = float(series[-1])
        else:
            # Long-lag: windowed annual analogue
            analogue_ord = target_ord - 365

            # Find all observations within ±14 days of analogue_ord
            diff = np.abs(day_ord - analogue_ord)
            window_mask = diff <= 14

            if window_mask.sum() >= 1:
                # Mean of all observations in the window
                prediction = float(series[window_mask].mean())
            else:
                # Fallback: single nearest observation to analogue_ord
                idx = int(np.argmin(diff))
                prediction = float(series[idx])

    # Ensure nonnegative and finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```

# Response format

Write one complete runnable forecasting program for the assigned direction. The task contract defines the inputs, output and resource limits.

1. Implement the assigned mechanism and use calendar dates throughout. For an initial model, implement the forecast directly from the task inputs. If a parent program is supplied, reuse the parts that fit the direction. For a repair, fix the failing operation and preserve the intended forecast on valid inputs.
2. Trace the supplied control input through the actual code, from input parsing to prediction. Verify the dates, horizon, branch and expected result, including types and units. Check one relevant boundary such as a missing observation or a zero denominator. Use the control data only for this check. Read every observation from the program's input at runtime. If the plan's example and its formula disagree, implement the intended mechanism within the task contract and explain the correction briefly in the module docstring.
3. Use a fallback only for a stated condition. Make sure a valid input reaches the main mechanism. Let unexpected implementation errors surface. For learned methods, align training features with the information and horizon available at forecast time.
4. Include all imports and the program entry point. Keep the module docstring focused on the mechanism, applicability and any material deviation. End the answer after the closing fence.

Return exactly one fenced Python code block and no surrounding prose.
