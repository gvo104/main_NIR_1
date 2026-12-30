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

sample_id: n006. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n002-d000", "hypothesis": "Florida influenza admissions repeat by calendar week, so the nearest prior-year admission count to target_end_date is a stronger seasonal signal than the last released value. This should reduce MAE by making the forecast depend on the target calendar, especially for the seven 161-203-day-lag origins where the last observation is months stale.", "implementation_instructions": "Write a single deterministic Python program. Read ./input/history.csv and ./input/task.json. Parse dates, sort by date, coerce admissions to float, and drop nonfinite rows. If no usable row remains, write 0. Let target = task target_end_date. Let candidate = target - 365 days. Find the history date minimizing abs(date - candidate); break ties by earlier date. If no prior-year date is available, fallback to the last admissions value, or 0 if history is empty. Otherwise prediction = admissions at the nearest prior-year date. Clip to nonnegative, enforce finiteness, and write {\"prediction\": number} to ./working/prediction.json. Use no network, randomness, or training; runtime is trivial.", "rationale": "In the supplied long_lag case, the target 2024-11-16 has a stale last observation 2024-04-27=266, while the prior-year week 2023-11-18=652 is directly aligned to the target and is currently discarded by the parent.", "title": "Nearest prior-year weekly anchor", "check": {"case_id": "short_lag", "observation_dates": ["2023-11-25", "2024-11-09"], "expected": "Nearest prior-year date to target 2024-11-23 is 2023-11-25 with admissions 701, so the forecast equals 701."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}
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
