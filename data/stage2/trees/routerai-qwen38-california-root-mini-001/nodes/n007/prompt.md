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

sample_id: n007. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n002-d001", "hypothesis": "For 14-day lag origins, target and latest observation share seasonal phase, so last year's seasonal ratio between target week and latest week applied to the current level captures week-over-week epidemic motion. It should lower short-lag MAE when the season is rising or falling and make forecasts depend on target_end_date.", "implementation_instructions": "Read task/history. Let last_date=max(date), last_val=admissions at last_date, lead=(target_end_date-last_date).days. If lead>28, use stale fallback: nearest released row to target_end_date-364d/-371d within 28d using the same tie rule, else last_val. If lead<=28, form target anchors target_end_date-364d/-371d and latest anchors last_date-364d/-371d. Find nearest released rows y_target and y_last by minimum date gap, tie by later date. If y_target and y_last exist and y_last>0, ratio=clamp(y_target/y_last, 0.0, 4.0) and prediction=last_val*ratio. If denominator zero or a required row is missing, prediction=last_val. If history empty, prediction=0. Coerce to finite nonnegative float.", "rationale": "short_lag supplies 2023-11-25=459 near target 2024-11-23 and 2023-11-11=231 near the prior-year counterpart of 2024-11-09=142; the parent discards this ratio and outputs 142.", "title": "Same-season year-over-year ratio for current targets", "check": {"case_id": "short_lag", "observation_dates": ["2023-11-25", "2023-11-11", "2024-11-09"], "expected": "lead 14; y_target=459 (2023-11-25), y_last=231 (2023-11-11), ratio=459/231, prediction=142*(459/231) approximately 282, not 142."}}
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
