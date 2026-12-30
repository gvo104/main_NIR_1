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

sample_id: n010. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n004-d000", "hypothesis": "Flu admissions follow an annual path. The prior-year ratio from the latest week to the target week estimates the seasonal step while respecting the better last-observation signal over multi-week averages. It should reduce MAE when the target week differs from the latest week, especially the 28 short-lag origins, and it makes predictions vary with target_end_date rather than repeat the latest value.", "implementation_instructions": "Read ./input/task.json for issue_date and target_end_date and ./input/history.csv; sort by date and keep only date <= issue_date. Compute T as the nearest kept row to target_end_date shifted one year back, using windows of 7, 14, and 21 days, ties later date. Let d0/v0 be the latest non-missing row. If d0 is missing, predict T if finite else 0. Otherwise compute L as the nearest kept row to d0 shifted one year back using the same windows. If v0 is finite, T and L exist, and L > 0, set r=T/L, truncate r to [0.25, 4], and predict max(0, v0*r). Else predict T if finite, else v0 if finite, else 0. If the result is not finite, use 0. Write a finite nonnegative number to ./working/prediction.json under key prediction. Deterministic, pandas/standard library only.", "rationale": "short_lag releases 2024-11-09=182, 2023-11-11=427, and 2023-11-25=534, a released seasonal progression that parent's last-observation rule discards.", "title": "Prior-year ratio seasonal scale", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "Branch: latest 2024-11-09=182, prior-year target 2023-11-25=534, prior-year latest 2023-11-11=427; prediction = 182*534/427 = 227.6066."}}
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
Last-observation persistence for Texas influenza hospital admissions.

Mechanism: Forecast = max(0, admissions of the last published weekly observation
on or before issue_date). This is the simplest possible persistence baseline.

Rationale: During volatile flu seasons, the most recent observation captures the
current level better than a multi-week average that mixes in stale values.
The parent (3-week average) scored MAE 672.89; the n000 persistence baseline
scored 514.29, suggesting that using only the latest value is superior.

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

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Safety: keep only observations published on or before issue_date
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    # Compute forecast: last observation persistence
    if len(df) == 0:
        prediction = 0.0
    else:
        # Walk backward from the last row to find a non-NaN value
        prediction = None
        for i in range(len(df) - 1, -1, -1):
            val = df["admissions"].iloc[i]
            if pd.notna(val):
                prediction = max(0.0, float(val))
                break

        if prediction is None:
            prediction = 0.0

    # Ensure finite nonnegative
    if not pd.notna(prediction) or prediction < 0 or prediction != prediction:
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
