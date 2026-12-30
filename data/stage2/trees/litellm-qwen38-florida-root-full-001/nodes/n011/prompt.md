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

sample_id: n011. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n004-d001", "hypothesis": "The single last observation is noisy at 1-week-ahead horizons (e.g., 347 in the short_lag case is a spike relative to prior weeks 101, 113). A recency-weighted average of the last 3 observations reduces single-week variance while preserving the most recent signal, expected to lower MAE on the 28 short-lag origins.", "implementation_instructions": "1. Read task.json and history.csv as in parent. 2. Compute target_lag_days. 3. If target_lag_days <= 14: (a) Take the last 3 observations (or all if fewer than 3 rows). (b) Apply weights [0.5, 0.3, 0.2] from most recent to oldest (if only 2 rows: [0.7, 0.3]; if 1 row: [1.0]). (c) prediction = weighted sum. 4. If target_lag_days > 14: use the damped blend from direction 1 (0.6 * recent + 0.4 * analogue) or fall back to persistence if analogue unavailable. 5. Fallback: if fewer than 1 row, prediction = 0. 6. Safety: if prediction not finite or negative, use median. 7. Write to ./working/prediction.json.", "rationale": "In the short_lag fixed case, the last observation (347 on 2024-11-09) is 3.4x the prior two weeks (101, 113), suggesting high week-to-week noise. The parent uses only this single spike value. A weighted average (weights 0.5, 0.3, 0.2 for most-recent to oldest) would yield ~187, closer to the underlying level.", "title": "Recency-weighted 3-week average for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "Prediction is the weighted average 0.5*347 + 0.3*101 + 0.2*113 = 186.8, which lies strictly between the min (101) and max (347) of the last 3 observations and is substantially below the parent's value of 347."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 416.54285714285714. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Lag-adaptive persistence/analogue switch for weekly Florida influenza hospital admissions.

Mechanism:
- Short-lag (target_lag_days <= 14): The most recent observation is used as the
  forecast (persistence). Flu admissions have strong week-to-week autocorrelation,
  so a 1-2 week old observation is a better predictor than a 52-week old analogue.
- Long-lag (target_lag_days > 14): The annual analogue (target_end_date - 364 days)
  is used. When recent data is 4-5 months stale and in a different seasonal position,
  the same calendar period from last year is the dominant signal.

Fallbacks:
- If history has fewer than 53 rows and target_lag_days > 14, use the median.
- If prediction is not finite or negative, use the median.

No material deviation from the assigned direction.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task.json for target_end_date
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    # Compute target_lag_days: gap between last observation and target
    target_lag_days = (target_end_date - df["date"].iloc[-1]).days

    if target_lag_days <= 14:
        # Short-lag: use most recent observation (persistence)
        prediction = float(df["admissions"].iloc[-1])
    else:
        # Long-lag: use annual analogue
        if n_rows < 53:
            # Fallback: insufficient history for reliable analogue
            prediction = float(df["admissions"].median())
        else:
            analogue_date = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - analogue_date).abs()
            min_diff_idx = int(date_diffs.idxmin())
            prediction = float(df.loc[min_diff_idx, "admissions"])

    # Safety: ensure prediction is finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = float(df["admissions"].median())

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
