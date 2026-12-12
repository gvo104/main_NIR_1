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

sample_id: n006. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n002-d000", "hypothesis": "When target_end_date is far beyond the last released week, the last observation is in the wrong season and can be repeated across stale origins. Forecasting from the nearest previous-year observation in the same week should reduce error on the 161-203-day lag origins while short-lag origins keep persistence.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse dates. Let last_date=max(date), last_val=admissions at last_date, lead=(target_end_date-last_date).days. If lead<=28, prediction=last_val. Else form anchors target_end_date-364d and target_end_date-371d. For each anchor, find the released row minimizing abs(date-anchor); among the two anchors choose the row with smaller gap, tie by later date. Accept if gap<=14, else accept nearest within 28, else fallback. If accepted, prediction=that row's admissions; otherwise prediction=last_val. If history empty or unreadable, prediction=0. Coerce to float, replace NaN with 0, and max(value,0).", "rationale": "long_lag has last 2024-04-27=151 but target 2024-11-16; available 2023-11-18=360 is the prior-year target week, information the parent discards.", "title": "Previous-year same-week anchor for stale targets", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27"], "expected": "lead 203 > 28; nearest prior-year target anchor is 2023-11-18, so prediction is 360 rather than last value 151."}}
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
"""
Naive Latest Observation forecaster for weekly California influenza hospital admissions.

Mechanism: The most recent observed admission count (by calendar date) is used
directly as the one-week-ahead point forecast. This is the simplest regime-agnostic
baseline: when the target is in the same seasonal phase as the last observation
(short lag), it captures current intensity well. For long lags where the season
changes dramatically, accuracy degrades, but the forecast remains valid and
deterministic.

Applicability: Any non-empty history with at least one dated observation.
Fallback: If history is empty or unreadable, output 0.

No learned parameters, no calendar alignment beyond selecting the latest date.
"""

import json
import os
import sys
import pandas as pd


def main():
    # Ensure output directory exists
    os.makedirs("./working", exist_ok=True)

    # Read task.json for context (not strictly needed for this model, but part of contract)
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    # Read history
    try:
        df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    except Exception:
        # Fallback: empty or unreadable history
        prediction = 0
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    if df.empty:
        prediction = 0
    else:
        # Identify the row with the maximum date (last observation)
        last_row = df.loc[df["date"].idxmax()]
        prediction = float(last_row["admissions"])

    # Ensure prediction is finite and nonnegative
    if not (prediction >= 0) or prediction != prediction:  # NaN check
        prediction = 0.0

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
