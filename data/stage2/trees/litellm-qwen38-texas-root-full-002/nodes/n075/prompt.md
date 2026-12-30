# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Texas influenza hospital admissions.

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
- 2022-10-01,129
- 2022-10-08,225
- 2022-10-15,311
- 2024-04-13,208
- 2024-04-20,190
- 2024-04-27,150

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n075. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n036-d001", "hypothesis": "For short-lag origins where target_end_date is within 28 days of the latest observation, the most recent one-week change contains momentum signal. Adding 25% of that one-step change to the latest value should reduce error when the series is accelerating or decelerating, with less overextrapolation than the 6-week trend ancestor.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv. Parse dates, sort ascending, and keep only rows with date <= min(issue_date, target_end_date). If no rows remain, write prediction 0.0. Let last_value be the final admissions and lag_days = (target_end_date - last_date).days. If lag_days > 28 or there are fewer than 2 finite nonnegative rows, use persistence: prediction = last_value (or 0.0 if no valid row). Otherwise let y1 be the final admissions and y0 be the immediately previous admissions, delta = y1 - y0, and prediction = y1 + 0.25 * delta. If y0 is missing or nonfinite, fall back to y1; if y1 is nonfinite, use the last finite nonnegative observation, else 0.0. No learned training or denominators are used. Clamp the final value to 0.0 if nonfinite or negative, and write the required JSON object to ./working/prediction.json.", "rationale": "The short_lag fixed input has recent rows 2024-11-02 with admissions 95 and 2024-11-09 with admissions 182, a one-week increase that the parent persistence forecast ignores.", "title": "Short-lag damped one-step momentum", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02"], "expected": "lag_days=14 <= 28, so the short-lag momentum branch is used; prediction = 182 + 0.25*(182-95) = 203.75."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 514.2857142857143. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Global persistence forecast for weekly Texas influenza hospital admissions.

Mechanism:
- Use the last available observation (as of the cutoff date) as the point
  forecast for the target week. This is the simplest possible baseline and
  has been shown to outperform more complex seasonal blends on this task.

Rationale:
- Pure persistence (n000) achieved MAE 514.29 across 35 validation origins,
  outperforming the parent n017 (MAE 539.25) which added a long-lag seasonal
  blend. The seasonal blend added net error on the 7 long-lag origins where
  the target is more than 28 days beyond the last observation.

Implementation:
1. Read ./input/task.json to get target_end_date and issue_date.
2. Read ./input/history.csv, parse dates, sort by date.
3. Filter to rows with date <= min(issue_date, target_end_date).
4. If no rows remain, set prediction = 0.0.
5. Otherwise, set prediction = float(last row's admissions).
6. Clamp to [0, inf): if not finite or < 0, set to 0.0.
7. Write {"prediction": prediction} to ./working/prediction.json.

Control check (n036):
- issue_date=2024-11-13, target_end_date=2024-11-23
- cutoff = min(2024-11-13, 2024-11-23) = 2024-11-13
- Last observation with date <= 2024-11-13 is 2024-11-09 with admissions=182
- prediction = 182.0 ✓
"""

import json
import os

import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target = pd.Timestamp(task["target_end_date"])

    # Cutoff: only use observations published by issue_date (and before target)
    if "issue_date" in task:
        cutoff = min(pd.Timestamp(task["issue_date"]), target)
    else:
        cutoff = target

    # Read and prepare history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Keep only rows with date <= cutoff
    df = df[df["date"] <= cutoff].reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        prediction = float(df["admissions"].iloc[-1])

    # Final safety: ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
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
