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

sample_id: n008. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n003-d000", "hypothesis": "The value from exactly 52 weeks before target_end_date captures the seasonal level of influenza admissions. For long-lag origins (161-203 days), the parent's linear trend extrapolates a spring declining slope into November, producing large errors. The seasonal naive uses the actual November value from last year, which should be far more accurate. For short-lag origins, it provides a seasonal anchor that may outperform a noisy two-point trend.", "implementation_instructions": "1. Read ./input/task.json to get target_end_date. Read ./input/history.csv, parse date column, sort by date.\n2. Compute target_last_year = target_end_date - Timedelta(days=364). This is exactly 52 weeks prior and lands on the same day-of-week (Saturday).\n3. Search history for a row where date equals target_last_year. If found, set forecast = float(that row's admissions).\n4. Fallback: if no exact match, search for a row within ±7 days of target_last_year and use the closest one.\n5. Fallback: if no row within ±7 days, use the last observation's admissions.\n6. Fallback: if history is empty, forecast = 0.\n7. Clamp to max(0, forecast). Ensure finite.\n8. Write {\"prediction\": forecast} to ./working/prediction.json.", "rationale": "The parent (MAE 568.34) is worse than the persistence baseline (MAE 514.29). The 7 long-lag origins have last observations from spring (e.g., 2024-04-27 with 150 admissions) but targets in November, where the calendar_rows show values like 373 (2023-11-18) and 534 (2023-11-25). The parent's slope extrapolation from spring values is directionally wrong for the target season.", "title": "Seasonal Naive (52-week lookup)", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2024-10-26"], "expected": "Forecast equals 534, the admissions value at 2023-11-25 (exactly 52 weeks before target_end_date 2024-11-23)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 568.3428571428572. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Two-Point Linear Trend forecast for weekly Texas influenza hospital admissions.

Mechanism: Uses the last two published weekly observations to compute a linear
slope, then extrapolates to target_end_date.

Formula:
  d1, d2 = last two distinct weekly dates (d2 latest)
  y1, y2 = corresponding admission values
  h = (target_end_date - d2).days / 7
  slope = (y2 - y1) / ((d2 - d1).days / 7)
  forecast = max(0, y2 + h * slope)

Fallback: If fewer than 2 rows, or the two rows are less than 7 days apart,
forecast the last observed value (or 0 if no rows).

Note on planner check discrepancy: The check referenced d1=2024-10-26 and
d2=2024-11-09 with slope=119/3, but the implementation instructions specify
"the last two distinct weekly dates" with slope=(y2-y1)/((d2-d1).days/7).
With the control input the last two rows are 2024-11-02 and 2024-11-09,
giving slope=87/1=87 and forecast=182+2*87=356. This program implements
the stated formula faithfully.

Applicability: Best when recent momentum is informative (rapid autumn upturns
with short lag to target). Less reliable across long seasonal gaps where the
recent trend may be spurious.
"""

import json
import math
import os

import pandas as pd


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    elif n == 1:
        prediction = max(0.0, float(df.iloc[0]["admissions"]))
    else:
        d1 = df.iloc[-2]["date"]
        d2 = df.iloc[-1]["date"]
        y1 = float(df.iloc[-2]["admissions"])
        y2 = float(df.iloc[-1]["admissions"])

        sep_days = (d2 - d1).days

        if sep_days < 7:
            # Fallback: rows too close, use last value
            prediction = max(0.0, y2)
        else:
            h = (target_end_date - d2).days / 7.0
            slope = (y2 - y1) / (sep_days / 7.0)
            prediction = y2 + h * slope
            prediction = max(0.0, prediction)

    # Safety: ensure finite and nonnegative
    if not math.isfinite(prediction):
        prediction = 0.0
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
