# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Florida influenza hospital admissions.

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
- 2022-10-01,78
- 2022-10-08,113
- 2022-10-15,101
- 2024-04-13,328
- 2024-04-20,243
- 2024-04-27,266

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n008. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n003-d000", "hypothesis": "When the last observation is within 28 days of target_end_date, the most recent value is the strongest predictor of the next week's admissions (the flu season is in a consistent phase). When the gap exceeds 28 days, the series is in a different seasonal phase and a same-period-last-year signal is needed. Using the correct signal per regime should reduce MAE well below both the pure persistence baseline (407.74) and the parent's uniform seasonal approach (738.07).", "implementation_instructions": "1. Read task.json to get target_end_date. Read history.csv. 2. Compute gap = (target_end_date - last_observation_date).days. 3. If gap <= 28: prediction = last observation's admissions value (persistence). 4. If gap > 28: compute target_month and target_wom (week_of_month = ceil(day/7)). Find all history rows matching (month == target_month) AND (wom == target_wom). If matches exist, prediction = mean of their admissions. If no matches, find the observation closest to (target_end_date - 364 days) within ±14 days and use its value. If still no match, use overall mean. 5. Clamp to nonnegative, ensure finite. Write to ./working/prediction.json. Fallback: if history is empty, output 0.0.", "rationale": "The persistence baseline (n000) achieves MAE 407.74 while the parent's uniform seasonal climatology achieves 738.07. Since 28 of 35 origins have a 14-day gap, the parent's seasonal averaging is applied in situations where the last observation is only one week old and far more informative. The parent discards temporal proximity entirely.", "title": "Lag-aware hybrid: persistence for short gap, seasonal for long gap", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "Gap is 14 days (<=28), so the program takes the persistence branch and outputs 347 (the admissions value on 2024-11-09, the last row)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 738.0714285714286. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal Climatology (multi-year same-week average) for weekly Florida influenza
hospital admissions.

Mechanism: Determine target month M and week-of-month W from target_end_date
(W = ceil(day_of_month / 7), since dates are Saturdays). Find all history rows
where month=M and week-of-month=W. Forecast = mean of their admissions.

Fallback: if only 1 match, use that value; if 0 matches, fall back to annual
analogue (target_end_date - 364 days). If that also doesn't exist, use the
overall mean of available history.

Note: The planner's check example cited 2022-11-19 as 517, but the released
CSV shows 518. The program reads actual values from the input file at runtime,
so the correct value from the data is used.
"""

import json
import math
import os
import pandas as pd


def week_of_month(day_of_month):
    """Compute week-of-month as ceil(day_of_month / 7)."""
    return math.ceil(day_of_month / 7)


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])

    # Determine target month and week-of-month
    M = target_end_date.month
    W = week_of_month(target_end_date.day)

    # Add month and week-of-month columns to history
    df["month"] = df["date"].dt.month
    df["dom"] = df["date"].dt.day
    df["wom"] = df["dom"].apply(week_of_month)

    # Find all rows matching target month and week-of-month
    matches = df[(df["month"] == M) & (df["wom"] == W)]

    if len(matches) > 0:
        prediction = float(matches["admissions"].mean())
    else:
        # Fallback: annual analogue (target_end_date - 364 days)
        annual_date = target_end_date - pd.Timedelta(days=364)
        annual_match = df[df["date"] == annual_date]
        if len(annual_match) > 0:
            prediction = float(annual_match["admissions"].iloc[0])
        else:
            # Further fallback: overall mean of available history
            prediction = float(df["admissions"].mean())

    # Ensure finite and nonnegative
    if not math.isfinite(prediction):
        prediction = float(df["admissions"].mean())
    prediction = max(0.0, prediction)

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
