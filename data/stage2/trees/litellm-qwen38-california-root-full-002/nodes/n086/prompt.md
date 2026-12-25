# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly California influenza hospital admissions.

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
- 2022-10-01,68
- 2022-10-08,92
- 2022-10-15,87
- 2024-04-13,178
- 2024-04-20,154
- 2024-04-27,151

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n086. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n042-d000", "hypothesis": "On 14-day short-gap origins, using the median of the last three weekly observations instead of the last value should reduce MAE when recent admissions are noisy and nonmonotonic, because it damps a single-week spike or dip while remaining close to the current level.", "implementation_instructions": "Read ./input/history.csv and ./input/task.json. Parse date, sort ascending, and keep rows with date <= issue_date. If n == 0, write 0.0. Let last_date and last_value be the final row. gap_days = (target_end_date - last_date).days. If gap_days <= 28 and n >= 3, forecast = median of the last three admissions values. Otherwise forecast = last_value. If selected values are NaN or Inf, replace them with 0 before computing; if n == 1 or 2, use the finite last value, or 0 if none. Clip to >=0, ensure finite, and write {\"prediction\": float} to ./working/prediction.json. Deterministic; no network.", "rationale": "short_lag recent rows show 2024-10-26=130, 2024-11-02=89, and 2024-11-09=142, a week-to-week reversal; trend n003 worsened MAE, indicating the last week is noisy rather than a stable rate.", "title": "Short-Gap Three-Week Median Persistence", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "gap=14 and n=111, so the short-gap branch uses median(142,89,130)=130.0."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 525.7714285714286. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Pure Persistence All Origins for weekly California influenza hospital admissions.

Mechanism:
- Read history sorted by date, take the last observed admissions value.
- Use that value directly as the one-week-ahead point forecast.
- Clip to nonnegative and ensure finiteness.

Rationale:
The parent (n020) used a seasonal-analogue blend for long-gap origins
(gap > 28 days), which added ~74.7 MAE per long-lag origin on average.
Pure persistence (ancestor n000) achieved MAE 525.77, which is 14.93
points better than the parent's 540.7. Since the 28 short-gap origins
use identical logic in both, the entire difference is attributable to
the 7 long-lag origins where the blend was applied. Removing the blend
and using the last observation for all 35 origins should reduce MAE
from 540.7 toward ~525.8.

Fallback: If history is empty (n == 0), write prediction 0.0.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    history_path = "./input/history.csv"
    task_path = "./input/task.json"
    output_path = "./working/prediction.json"

    os.makedirs("./working", exist_ok=True)

    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open(task_path, "r") as f:
        task = json.load(f)

    n = len(df)

    if n == 0:
        forecast = 0.0
    else:
        forecast = float(df["admissions"].iloc[-1])

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

    prediction = {"prediction": float(forecast)}
    with open(output_path, "w") as f:
        json.dump(prediction, f)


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
