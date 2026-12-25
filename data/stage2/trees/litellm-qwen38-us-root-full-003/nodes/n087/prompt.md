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

sample_id: n087. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n042-d001", "hypothesis": "For gap <= 21 origins, persistence ignores recent acceleration. Extrapolating the last positive day-to-day change to the actual target gap, while capping at the prior-year same week when it is above the current level, should reduce underprediction on rising short-lag seasons without replacing persistence on flat or declining weeks.", "implementation_instructions": "Read/filter history as in the parent: keep date <= issue_date and date < target_end_date; if empty write 0. Let last_date/y_last be the last row and prev_date/y_prev the previous row; gap=(target_end_date-last_date).days. If gap <= 21, len>=2, y_last>0, y_prev>0, and y_last>y_prev: days_between=(last_date-prev_date).days; if days_between>0, trend=y_last + ((y_last-y_prev)/days_between)*gap, else trend=y_last. Find seasonal row with date == target_end_date - 364 days. If seasonal exists and seasonal >= y_last, forecast=min(trend, seasonal); else forecast=trend if trend>y_last else y_last. If trend is nonfinite, use y_last. All other cases use y_last. Clip nonnegative, replace nonfinite with 0, write prediction.json.", "rationale": "Ancestors show broad recent averages were worse than persistence, so this keeps persistence as the floor. short_lag recent rows show 2024-10-26=1070, 2024-11-02=1440, 2024-11-09=2516, and calendar row 2023-11-25=4387 is a same-week prior-year value. The parent would output only 2516, discarding the positive trend and seasonal magnitude available at issue time.", "title": "Short-lag positive trend with prior-year cap", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2023-11-25"], "expected": "gap=14 and 2516>1440 trigger trend branch; trend=2516+(2516-1440)/7*14=4668, prior-year 2023-11-25=4387 caps it, so prediction is 4387."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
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
