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

sample_id: n086. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n042-d000", "hypothesis": "The seasonal branch adds ~44 MAE per long-lag origin (parent 416.54 vs n000 persistence 407.74). Removing it and using the last observed value for all 35 origins should recover MAE to ~407.74. The last April value is closer to the true November target than last year's November median, indicating year-to-year seasonal amplitude varies more than the within-season level shift.", "implementation_instructions": "1. Read ./input/history.csv (columns: date, admissions) and ./input/task.json (issue_date, reference_date, target_end_date).\n2. Parse dates, sort by date ascending.\n3. If df is empty, write {\"prediction\": 0.0} and return.\n4. Set prediction = float(df.iloc[-1]['admissions']).\n5. If prediction is not finite or < 0, set to 0.0.\n6. Write {\"prediction\": prediction} to ./working/prediction.json.\n\nNo seasonal lookup, no lag computation, no branching. The single rule is: forecast = most recent observed admissions.", "rationale": "n000 (pure persistence, MAE 407.74) outperforms the parent (MAE 416.54) by 8.8 points. The parent's long-lag seasonal median branch is the sole difference, and it is harmful on all 7 long-lag origins.", "title": "Pure persistence for all origins", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2024-04-20", "2024-04-13"], "expected": "prediction equals 266.0 (the last observed value on 2024-04-27), confirming the seasonal branch is removed and persistence is used regardless of lag."}}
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
Robust seasonal median for long-lag forecasting of weekly Florida influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json. Parse dates, sort by date.
  2. Compute lag_days = (target_end_date - last_observed_date).days.
  3. If lag_days <= 28: the most recent observation is the best short-horizon predictor.
     Set prediction = last_val.
  4. If lag_days > 28: compute seasonal_date = target_end_date - 364 days.
     Find all history rows where |row.date - seasonal_date| <= 21 days.
     If at least one row exists in that window, prediction = median of those rows' admissions.
     Otherwise expand the window to ±35 days. If still no rows, fall back to last_val.
  5. Ensure the prediction is finite and nonnegative; otherwise set to 0.

Rationale:
  The parent (n020) uses a single-point seasonal fallback (closest row to target_end_date - 364d).
  A single seasonal point is noisy; taking the median of all history rows within ±21 days of
  the seasonal date reduces variance in the long-lag forecast. This is expected to lower MAE
  on the 7 long-lag origins where the parent's single-point seasonal fallback adds ~44 extra
  error per origin versus pure persistence.

Control trace (issue_date=2024-11-06, target_end_date=2024-11-16):
  - Last row: 2024-04-27, admissions=266
  - lag_days = (2024-11-16 - 2024-04-27).days = 203
  - 203 > 28 → long-lag branch
  - seasonal_date = 2024-11-16 - 364 days = 2023-11-18
  - Rows within ±21 days of 2023-11-18: includes 2023-11-18 (652) and potentially others
  - prediction = median of those values (>= 1 value in window)
"""

import json
import os
import pandas as pd
import numpy as np


def main():
    # Read inputs
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open("./input/task.json") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # If no rows, write 0
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    last_date = df.iloc[-1]["date"]
    last_val = float(df.iloc[-1]["admissions"])

    # Compute lag in days
    lag_days = (target_end_date - last_date).days

    if lag_days <= 28:
        # Short-lag branch: persistence
        prediction = last_val
    else:
        # Long-lag branch: robust seasonal median
        seasonal_date = target_end_date - pd.Timedelta(days=364)

        # Try ±21 days first
        mask_21 = (df["date"] - seasonal_date).abs() <= pd.Timedelta(days=21)
        window_21 = df.loc[mask_21, "admissions"]

        if len(window_21) >= 1:
            prediction = float(np.median(window_21.values))
        else:
            # Expand to ±35 days
            mask_35 = (df["date"] - seasonal_date).abs() <= pd.Timedelta(days=35)
            window_35 = df.loc[mask_35, "admissions"]

            if len(window_35) >= 1:
                prediction = float(np.median(window_35.values))
            else:
                # No seasonal rows found; fall back to last value
                prediction = last_val

    # Ensure finite and nonnegative
    prediction = float(prediction)
    if not np.isfinite(prediction) or prediction < 0:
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
