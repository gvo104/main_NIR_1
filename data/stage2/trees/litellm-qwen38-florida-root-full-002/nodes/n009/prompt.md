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

sample_id: n009. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n003-d001", "hypothesis": "For origins where the last observation is more than 28 days before target, the single most informative signal is the admission count on the same calendar position last year (exactly 364 days = 52 weeks prior, preserving day-of-week). This is a cleaner seasonal signal than averaging all same-month/same-week-of-month rows across years, because it captures the exact seasonal phase and avoids diluting with non-comparable weeks.", "implementation_instructions": "1. Read task.json to get target_end_date. Read history.csv. 2. Compute gap = (target_end_date - last_observation_date).days. 3. If gap <= 28: prediction = last observation's admissions value (persistence). 4. If gap > 28: compute analogue_date = target_end_date - 364 days. Find the history row whose date is closest to analogue_date (within ±7 days). If found, prediction = that row's admissions. If no row within ±7 days, fall back to month/wom matching (same as parent). If no match at all, use overall mean. 5. Clamp to nonnegative, ensure finite. Write to ./working/prediction.json. Fallback: if history is empty, output 0.0.", "rationale": "The parent averages all rows matching the target month and week-of-month, which for a November target with 2+ years of data would blend 2022 and 2023 values that may reflect very different flu seasons. The long_lag fixed input shows 2023-11-18 (652) is the exact 52-week analogue of target 2024-11-16, providing a direct and unambiguous seasonal reference.", "title": "364-day annual analogue for long-gap origins", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27", "2024-04-20"], "expected": "Gap is 203 days (>28), so the program takes the annual-analogue branch. target_end_date (2024-11-16) minus 364 days = 2023-11-18, which exists in history with value 652. The forecast should be 652."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}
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
