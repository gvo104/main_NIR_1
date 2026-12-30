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

sample_id: n005. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n001-d001", "hypothesis": "When the last observation is more than 28 days before target_end_date (the 7 long-lag origins with 161-203 day gaps), the same-week-last-year observation (target_end_date minus 364 days) captures the seasonal level far better than a 5-6 month stale value. For short-lag origins (28 of 35), the last observation remains the best predictor. Expected effect: substantial MAE reduction on the 7 long-lag origins where the parent uses a stale spring value to predict a November flu-season target.", "implementation_instructions": "1. Read ./input/task.json for issue_date and target_end_date. 2. Read ./input/history.csv, parse dates, sort by date, filter to date <= issue_date. 3. If no rows, prediction = 0.0. 4. Compute lag_days = (target_end_date - last_obs_date).days. 5. If lag_days <= 28: prediction = max(0.0, last_obs_admissions). 6. If lag_days > 28: compute seasonal_target = target_end_date - timedelta(days=364). Find the row in history whose date is closest to seasonal_target (exact match preferred since all dates are Saturdays). If found and its admissions is non-NaN, prediction = max(0.0, that row's admissions). If no row within 7 days of seasonal_target exists, fall back to last_obs_admissions. 7. Ensure prediction is finite and nonnegative. 8. Write {\"prediction\": prediction} to ./working/prediction.json. Fallback: if seasonal lookup finds no match within 7 days, use the last observation. If history is empty, use 0.0.", "rationale": "In the long_lag case, the last observation is 2024-04-27 (150 admissions, 203 days before target 2024-11-16), while the same-week-last-year 2023-11-18 shows 373 admissions. November is peak flu season; using the April value of 150 to predict a November target is systematically too low. The calendar_rows confirm 2023-11-18 is available in history.", "title": "Seasonal persistence for long-lag origins", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18"], "expected": "prediction equals 373.0, the same-week-last-year value at 2023-11-18, since lag 203 > 28 triggers the seasonal branch and 2024-11-16 minus 364 days = 2023-11-18"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 339}, {"date": "2024-03-30", "admissions": 301}, {"date": "2024-04-06", "admissions": 247}, {"date": "2024-04-13", "admissions": 208}, {"date": "2024-04-20", "admissions": 190}, {"date": "2024-04-27", "admissions": 150}], "calendar_rows": [{"date": "2023-11-18", "admissions": 373}, {"date": "2023-04-29", "admissions": 110}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 672.8857142857142. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Recent Three-Week Average for Texas influenza hospital admissions.

Mechanism: Forecast = max(0, mean of the last 3 published weekly admissions).
When fewer than 3 rows are available, use the mean of all available rows.
This is a short-run persistence baseline that works best when the latest
observation is close to target_end_date (short lag). For long lags it serves
as a stale level fallback.

No material deviation from the selected planner direction.
"""

import json
import os
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Safety: keep only observations published on or before issue_date
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    # Compute forecast
    if len(df) == 0:
        prediction = 0.0
    elif len(df) < 3:
        prediction = max(0.0, float(df["admissions"].mean()))
    else:
        prediction = max(0.0, float(df["admissions"].iloc[-3:].mean()))

    # Ensure finite nonnegative
    if not pd.notna(prediction) or prediction < 0:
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
