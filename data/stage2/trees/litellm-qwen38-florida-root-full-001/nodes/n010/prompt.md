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

sample_id: n010. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n004-d000", "hypothesis": "The annual analogue over-predicts on long-lag origins relative to pure persistence (parent MAE 416.54 > persistence baseline 407.74, difference attributable to 7 long-lag origins). A convex blend of the recent level and the annual analogue reduces the variance of the extreme seasonal jump while retaining the seasonal signal, expected to lower MAE on those 7 origins.", "implementation_instructions": "1. Read task.json for target_end_date and history.csv as in parent. 2. Compute target_lag_days = (target_end_date - last_obs_date).days. 3. If target_lag_days <= 14: prediction = last observation (unchanged from parent). 4. If target_lag_days > 14: (a) Find the annual analogue date = target_end_date - 364 days; locate the closest observation in history to that date (same as parent). (b) Compute recent_level = last observation value. (c) prediction = 0.6 * recent_level + 0.4 * analogue_value. 5. Fallback: if n_rows < 53 or analogue date has no match within 21 days, fall back to persistence (last observation). 6. Safety: if prediction is not finite or negative, use median. 7. Write to ./working/prediction.json.", "rationale": "Ancestor n000 (pure persistence, MAE 407.74) outperforms the parent (MAE 416.54) by ~9 points. Since the only difference is the long-lag branch (7 origins), the annual analogue must be systematically worse than persistence on those origins. In the long_lag fixed case, the analogue (2023-11-18, value 652) is 2.5x the recent level (266), suggesting the raw analogue is too extreme.", "title": "Damped seasonal blend for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2024-04-20", "2023-11-18"], "expected": "Prediction is a convex combination of recent value 266 and analogue ~652, yielding a value strictly between 266 and 652 (approximately 422 with 0.6/0.4 weights)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}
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
