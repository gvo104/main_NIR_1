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

sample_id: n008. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n003-d000", "hypothesis": "Flu admissions are strongly annual. Scaling the previous-year target-week value by the current last observation divided by its previous-year counterpart uses the seasonal calendar and recent intensity. It should reduce MAE on the 28 fourteen-day origins when the season is building and on the 161-203-day origins where the same stale spring last observation is repeated across targets.", "implementation_instructions": "Read ./input/task.json and history.csv; parse date, sort, keep date <= issue_date. Build a date-to-admissions map. Let t=target_end_date, d_last=max date, y_last=value[d_last]. Find y_t364 at t-364 days and y_dlast364 at d_last-364 days; if exact missing use nearest within 3 days, else absent. If y_t364 exists: if y_dlast364 exists and >0, pred=y_t364*y_last/y_dlast364; if y_dlast364 is 0 or missing, pred=y_t364. If y_t364 missing: pred=y_last if y_last exists else 0. If pred is NaN, Inf, or <0, set 0. Write prediction.", "rationale": "The ancestor path is two last-observation baselines with the same 275.23 MAE and diagnostic repeated_predictions. In short_lag, last 2024-11-09=34, its 52-week counterpart 2023-11-11=54, and target 2023-11-25=102 show a seasonal jump that naive 34 discards.", "title": "52-week seasonal ratio forecast", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "Takes seasonal-ratio branch and writes 102.0*34.0/54.0 = 64.2222222222 (finite nonnegative)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 275.22857142857146. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Naive Last Observation forecast for weekly Illinois influenza hospital admissions.

Mechanism: The forecast is the admissions value of the last row in history.csv,
clamped to be nonnegative. This serves as a simple baseline that captures the
current level when the last observation is recent (short-lag regime). In the
long-lag regime (last observation > 60 days before target), this provides an
unreliable estimate from the wrong season.

Applicability: Most reliable when the last observation is 1-2 weeks old and
in-season. Unreliable when there is a large seasonal gap between the last
observation and the target date.

No fitting or calendar computation needed.
"""

import json
import os
import pandas as pd


def main():
    # Read task.json
    task_path = "./input/task.json"
    with open(task_path, "r") as f:
        task = json.load(f)

    # Read history
    history_path = "./input/history.csv"
    df = pd.read_csv(history_path, parse_dates=["date"])

    # Handle edge case: empty history
    if len(df) == 0:
        prediction = 0.0
    else:
        # Get the last row's admissions value
        last_value = df.iloc[-1]["admissions"]
        prediction = max(0, float(last_value))

    # Ensure prediction is finite and nonnegative
    if not (prediction == prediction):  # NaN check
        prediction = 0.0
    if prediction < 0:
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
