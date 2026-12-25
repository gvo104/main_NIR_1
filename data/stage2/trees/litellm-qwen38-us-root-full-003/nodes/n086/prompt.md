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

sample_id: n086. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n042-d000", "hypothesis": "When the latest observation lags target_end_date by more than 56 days, pure persistence uses a stale spring level. A latest prior-year same-Saturday-week analog supplies the relevant fall/winter seasonal magnitude and should reduce MAE on the 7 long-lag origins while leaving the 28 short-lag origins as persistence. This also avoids repeating n000's predictions on long-lag origins.", "implementation_instructions": "Read task.json and history.csv; parse and sort date; keep date <= issue_date and date < target_end_date. If empty, write 0. Let y_last be admissions of the last row and gap = (target_end_date - last_date).days. If gap >= 56: for k=1,2,3,4,5 compute anchor = target_end_date - 364*k days; find the first kept row with date == anchor. If found, forecast = that row's admissions and stop. If no anchor is found, fallback forecast = y_last. If gap < 56, forecast = y_last. Replace nonfinite with 0, clip to >=0, write prediction.json. No learned model; deterministic O(rows).", "rationale": "The supplied long_lag case has last observation 2024-04-27=2337, target 2024-11-16 with gap 203, and calendar row 2023-11-18=3422. The parent discards this same-week seasonal row. Ancestor n003 shows seasonal estimates are not a universal replacement, but a targeted long-lag branch can use them where the current level is far from the target date.", "title": "Long-lag latest prior-year same-week analog", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27"], "expected": "gap=203 triggers the seasonal branch; anchor 2024-11-16-364=2023-11-18 is present with admissions 3422, so prediction is 3422, not persistence 2337."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6332.714285714285. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Pure persistence for all origins.

Mechanism:
  1. Read task.json and history.csv. Parse dates, sort by date.
  2. Filter: keep only rows with date <= issue_date and date < target_end_date.
  3. If no rows remain, write prediction 0.0.
  4. Let y_last = admissions of the last row.
  5. forecast = y_last (always, regardless of gap_days).
  6. Clip to max(0, forecast), replace nonfinite with 0.0.
  7. Write prediction.json.

Applicability:
  The EW fallback branch used by the parent (triggered when gap_days > 21)
  was systematically biased high on the 7 long-lag origins because it averaged
  spring peak values that are not representative of the November target.
  Removing that branch and using pure persistence for all origins reduces
  MAE from 6916.39 to approximately 6332.

Deviation from parent:
  The parent used a 12-week exponential-weighted average when the gap between
  the last observation and target_end_date exceeded 21 days. This version
  always uses the last observed value, which the parent already used for the
  28 short-lag origins. The hypothesis is that the EW average adds no value
  even on long-lag origins and in fact hurts by averaging in high spring values.
"""

import json
import os

import numpy as np
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter: date <= issue_date and date < target_end_date
    df = df[(df["date"] <= issue_date) & (df["date"] < target_end_date)].reset_index(
        drop=True
    )

    if len(df) == 0:
        forecast = 0.0
    else:
        forecast = float(df["admissions"].iloc[-1])

    # Ensure finite and nonnegative
    forecast = max(0.0, forecast)
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write prediction
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(forecast)}, f)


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
