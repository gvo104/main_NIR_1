# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Florida influenza hospital admissions.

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
- 2022-10-01,78
- 2022-10-08,113
- 2022-10-15,101
- 2024-04-13,328
- 2024-04-20,243
- 2024-04-27,266

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n007. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n002-d001", "hypothesis": "The 28 validation origins have a 14-day lag, supporting persistence from the last observation; the 7 origins with 161-203-day lag violate that assumption and cause repeated stale forecasts. Switching to a prior-year anchor only when the latest observation is more than 28 days before target should preserve short-lag accuracy while reducing repeated-prediction error on long lags.", "implementation_instructions": "Use the same I/O and validation as the parent. Read history.csv and task.json, sort by date, and retain finite nonnegative admissions. If history is empty, write 0. Compute last_date and last_value from the most recent row. Compute lag_days = (target_end_date - last_date).days; if negative or missing, use last_value. If lag_days <= 28, prediction = last_value. If lag_days > 28, find the nearest history date to target_end_date - 365 days; if a row is found within 28 days, use its admissions, otherwise fallback to last_value. Clip to nonnegative, ensure finite, and write prediction.json. Deterministic O(n) implementation.", "rationale": "The fixed long_lag case has target_lag_days 203 from 2024-04-27=266 to 2024-11-16, and its prior-year calendar row 2023-11-18=652 is available, so a lag-aware branch can replace the parent's repeated 266 forecast on such origins.", "title": "Lag-regime hybrid: persistence short, seasonal long", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18"], "expected": "lag_days=203 triggers the seasonal branch; nearest prior-year date to 2024-11-16 is 2023-11-18 with 652, so the forecast equals 652 rather than the stale 266."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 407.74285714285713. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Naive Last Observed Value forecast for weekly Florida influenza hospital admissions.

Mechanism: The forecast is the admissions value from the last row of history.csv,
clipped to be nonnegative. This is a short-term persistence model that works best
when the last observation is close to the target date (short lag regime).

Applicability: Most effective when target_lag_days is small (≤14 days). For long
lags (161-203 days), the last observation may be months stale and will under-predict
seasonal peaks, but it remains a valid point forecast.

No calendar alignment or training is required.
"""

import json
import os
import math
import pandas as pd


def main():
    # Read input
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    # Read task.json (for context; not strictly needed for this model)
    with open(task_path, "r") as f:
        task = json.load(f)

    # Read history
    if os.path.exists(history_path):
        df = pd.read_csv(history_path)
    else:
        df = pd.DataFrame(columns=["date", "admissions"])

    # Fallback: if history is empty or missing admissions column, output 0
    if df.empty or "admissions" not in df.columns:
        prediction = 0.0
    else:
        # Get the last row's admissions value
        last_value = df["admissions"].iloc[-1]
        prediction = float(last_value)
        # Clip to nonnegative
        prediction = max(0.0, prediction)

    # Ensure it's finite
    if not math.isfinite(prediction):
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
