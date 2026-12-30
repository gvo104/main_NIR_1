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

sample_id: n084. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n041-d000", "hypothesis": "The parent's logic (persistence for short-lag, windowed annual analogue for long-lag) is sound; the only failure is the pandas API call. Using df[\"date\"].apply(lambda x: x.toordinal()) on Timestamp objects will produce the same integer ordinals and restore the intended forecast. Expected MAE should match n008's 265.1 or better since the windowed analogue reduces variance on long-lag origins.", "implementation_instructions": "1. Load task.json to get target_end_date; compute target_ord = pd.to_datetime(task['target_end_date']).toordinal(). 2. Load history.csv, parse dates with pd.to_datetime, sort by date. 3. Compute day_ord = df['date'].apply(lambda x: x.toordinal()).values.astype(np.int64). 4. If series empty, prediction=0. 5. Compute lag_days = target_ord - int(day_ord[-1]). 6. If lag_days <= 30: prediction = float(series[-1]) (persistence). 7. Else: analogue_ord = target_ord - 365; diff = np.abs(day_ord - analogue_ord); window_mask = diff <= 14; if window_mask.sum() >= 1: prediction = float(series[window_mask].mean()); else: prediction = float(series[np.argmin(diff)]). 8. Clamp to max(0.0, prediction); if not finite, set 0. 9. Write {\"prediction\": prediction} to ./working/prediction.json. Fallback for empty history: prediction=0. No external packages beyond numpy, pandas, json, os needed.", "rationale": "The error message shows AttributeError: 'DatetimeProperties' object has no attribute 'toordinal'. pandas Timestamp objects do have .toordinal(), but the .dt accessor does not expose it. The fix is a one-line change that preserves all downstream arithmetic.", "title": "Fix ordinal via Timestamp.apply", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "lag_days = 14 <= 30, so the short-lag branch fires and prediction equals the last observation value 34 (from 2024-11-09)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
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
