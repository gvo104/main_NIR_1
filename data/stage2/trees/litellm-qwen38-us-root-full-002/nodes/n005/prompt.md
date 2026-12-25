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

sample_id: n005. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n001-d001", "hypothesis": "For the 28 origins whose target is 14 days after the latest observation, recent weekly increments contain onset momentum that the parent discards. A damped linear trend should forecast above the last value when recent admissions are rising and below when falling. For long gaps, trend extrapolation is unreliable, so use the prior-year target-date anchor to avoid repeated end-of-season forecasts.", "implementation_instructions": "Read and filter as above; sort by date. Let target = target_end_date. Compute seasonal_anchor: anchor_date = target - 52 weeks; use exact value, else nearest available within 7 days, else median of rows between target - 56 weeks and target - 48 weeks, else last value, else 0. Let last be the maximum-date row and gap_days = (target - last.date).days. If 0 < gap_days <= 21 and at least 3 rows have date >= last.date - 35 days, take the last up to 4 such rows. For consecutive pairs with delta_days > 0, slope_i = (y_i - y_prev) / (delta_days / 7.0); let s = median(slope_i). If s > 0 and finite, p = last.y + 0.8 * s * (gap_days / 7.0); use p if finite and p >= 0. If trend preconditions fail or p invalid, use seasonal_anchor. Skip zero delta_days; if no valid slope, use seasonal_anchor. Clip p >=0. Deterministic O(n).", "rationale": "Parent's code uses only df.iloc[-1], so in short_lag it discards the visible rise from 2024-10-26=1070 through 2024-11-09=2516 toward target 2024-11-23.", "title": "Short-lag damped trend with seasonal fallback", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"], "expected": "gap_days=14<=21 and the recent values 1070, 1440, 2516 are increasing, so the positive-slope trend branch is taken and prediction > 2516.0."}}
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
Naive last-observation model for weekly US influenza hospital admissions.

Mechanism: The forecast is simply the most recent observed admissions value
from history.csv. During seasonal onset (short-lag origins, ~14 days from last
observation to target), the series is rising so this provides a valid lower-bound
anchor. For long-lag origins (last observation is end-of-season, up to 203 days
before target), it underperforms but still produces a valid finite nonnegative
number.

Applicability: All 35 rolling forecast origins. Minimum data: 1 row.
Fallback: if history.csv is empty, prediction is 0.
"""

import json
import os

import pandas as pd


def main():
    history_path = "./input/history.csv"

    df = pd.read_csv(history_path)

    if df.empty:
        prediction = 0.0
    else:
        prediction = float(df.iloc[-1]["admissions"])

    # Ensure nonnegative (admissions are nonnegative integers, but guard just in case)
    prediction = max(0.0, prediction)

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
