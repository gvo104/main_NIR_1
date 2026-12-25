# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly New York influenza hospital admissions.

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
- 2022-10-01,28
- 2022-10-08,38
- 2022-10-15,48
- 2024-04-13,366
- 2024-04-20,217
- 2024-04-27,163

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n005. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n001-d001", "hypothesis": "When gap > 28 days, using the geometric mean of last year's seasonal value and the last observed value provides a more robust forecast than last year's value alone, because it incorporates current-year activity as a floor while preserving the seasonal anchor. This prevents underprediction when the current season is stronger than last year's at the same calendar period. Expected benefit: reduces MAE on the 7 long-lag origins where inter-year severity differs.", "implementation_instructions": "1. Read task.json to get target_end_date; read history.csv and sort by date.\n2. Compute gap_days = (target_end_date - last_date).days.\n3. If gap_days > 28 (long-lag branch):\n   a. Compute target_last_year = target_end_date - 364 days.\n   b. Find the observation in history whose date is closest to target_last_year; call its value seasonal_val.\n   c. Let last_val = last observed admissions value.\n   d. If seasonal_val > 0 and last_val > 0: prediction = sqrt(seasonal_val * last_val) (geometric mean).\n   e. Else (fallback): prediction = max(seasonal_val, last_val) if one is zero; if both zero, prediction = 0.\n   f. Clamp prediction to max(0, prediction).\n4. If gap_days <= 28 (short-lag branch): keep parent logic (persistence: last observed value).\n5. Write prediction to ./working/prediction.json.", "rationale": "In the long_lag case, last year's target period (2023-11-18) was 123, but this year's recent activity peaked at 411 (2024-04-06) versus only 37 last year at the comparable date (2023-04-29), indicating a much stronger season this year. The parent predicts 123, which may underpredict. The geometric mean sqrt(163*123)≈141.6 provides a modest upward adjustment that acknowledges current-year strength without over-committing to an extreme ratio.", "title": "Geometric-mean seasonal blend for long lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18"], "expected": "Prediction = sqrt(163 * 123) ≈ 141.6, which is between the last observed value (163) and the seasonal anchor (123)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 349.74285714285713. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Persistence forecast with seasonal-naive fallback for weekly NY influenza admissions.

Mechanism:
  - If the gap between the last observed date and target_end_date is <= 28 days,
    use the last observed value (persistence).
  - Otherwise, fall back to seasonal naive: find the observation whose date is
    closest to (target_end_date - 364 days) and use its value.
  - Clamp to max(0, prediction).

Applicability:
  - Short gaps (<= 28 days): the last observation reflects the current state
    of the season and is a reasonable one-week-ahead forecast.
  - Long gaps (> 28 days): the last observation is from a different seasonal
    phase, so we anchor to the same calendar period last year.
"""

import json
import os
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    last_date = df["date"].iloc[-1]
    last_val = df["admissions"].iloc[-1]

    gap_days = (target_end_date - last_date).days

    if gap_days <= 28:
        # Persistence: last observed value is the best single estimate
        prediction = float(last_val)
    else:
        # Seasonal naive fallback: find observation closest to same date last year
        target_last_year = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - target_last_year).abs()
        idx = diffs.idxmin()
        prediction = float(df["admissions"].iloc[idx])

    # Clamp to nonnegative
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
