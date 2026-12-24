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

sample_id: n087. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n042-d001", "hypothesis": "When the latest observation is 150+ days before target and a prior-year same-week observation is available, moving 10% toward that seasonal value should reduce MAE on the 7 long-lag origins when the stale last value is modestly below the seasonal level, while limiting harm versus the 50/50 blend that increased MAE from 525.77 to 540.7.", "implementation_instructions": "Read history and task. Parse dates, sort, keep date <= issue_date. If n == 0, write 0.0. last_value = final admissions, last_date = final date. gap_days = (target_end_date - last_date).days. If gap_days > 150: find the released row closest to target_end_date - 364 days; if none, try target_end_date - 365 days; accept a match within 7 days, tie choose earlier date. If a finite prior_value is found, forecast = 0.9*last_value + 0.1*prior_value. If no match or prior_value nonfinite, forecast = last_value. If last_value nonfinite, replace with 0 before blending. If gap_days <= 150, forecast = last_value. No denominators; zero matches fall back to persistence. Clip nonnegative, ensure finite, write prediction.", "rationale": "long_lag supplies last observation 2024-04-27=151 and prior-year target-week 2023-11-18=360, while ancestor n042 showed removing the 50/50 seasonal blend improved MAE to the persistence level.", "title": "Long-Gap Ten-Percent Prior-Year Same-Week Blend", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18"], "expected": "gap=203 and prior match 2023-11-18=360, so prediction = 0.9*151 + 0.1*360 = 171.9."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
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
