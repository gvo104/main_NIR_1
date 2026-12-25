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

sample_id: n021. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n009-d001", "hypothesis": "When the latest released observation is more than 28 days before target_end_date, the current level is from a different season; the same Saturday 364 days earlier carries the target's seasonal state and is expected to reduce MAE on the 7 long-lag origins.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv. Parse dates, sort by date, and keep rows with date <= issue_date and date < target_end_date. If no rows remain, write 0.0. Let last_date and y_last be the latest row. Compute gap_days=(target_end_date-last_date).days. If gap_days <= 28, forecast=y_last. Else set candidate=target_end_date minus 364 days, which preserves Saturday alignment. If candidate is present in the filtered history, forecast that row's admissions. If not, search for the nearest row to candidate within 7 days, preferring smaller absolute day difference and earlier date; use that value if found. If no seasonal row is found, fallback to y_last. Clip to max(0,forecast), replace nonfinite with 0.0, and write prediction.json with key 'prediction' and value float(forecast). No averaging denominator is used; empty-history fallback returns 0.", "rationale": "Fixed long_lag has last observation 2024-04-27=2337, target 2024-11-16, gap 203 days, and a released prior same-week row 2023-11-18=3422; the parent discards this target-calendar signal and weights late-spring values.", "title": "Long-gap previous-year same-week analogue", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27"], "expected": "gap_days=203, so the long-gap branch activates; target_end_date minus 364 days is 2023-11-18 and its released value is 3422, so prediction equals 3422."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 13439.066696423635. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Exponentially weighted recent average (uniform across lags).

Mechanism:
  1. Read task.json and history.csv. Sort by date.
  2. Take the last N = min(12, len(df)) observations.
  3. Assign exponential weights: w_i = 0.5 ** (i / half_life) where i is the
     number of weeks from the most recent observation (i=0 for most recent,
     i=1 for one week prior, etc.) and half_life = 4.0.
  4. forecast = sum(w_i * y_i) / sum(w_i).
  5. Clip to max(0, forecast).
  6. Fallback: if len(df) == 0, forecast = 0. If len(df) == 1, forecast =
     that single value.
  7. Ensure finite and nonnegative. Write to ./working/prediction.json.

Applicability:
  Provides a robust level estimate that naturally adapts to the data
  availability. For short-lag origins the most recent points dominate; for
  long-lag origins it still reflects the last observed level rather than an
  uncertain seasonal analogue. No lag-based switching needed.
"""

import json
import os

import numpy as np
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        forecast = 0.0
    elif len(df) == 1:
        forecast = float(df["admissions"].iloc[0])
    else:
        # Take the last N observations
        n = min(12, len(df))
        recent = df.tail(n).reset_index(drop=True)

        # Assign exponential weights: i=0 is most recent (last row)
        # i increases going backwards in time
        i = np.arange(n - 1, -1, -1)  # i = n-1, n-2, ..., 1, 0
        half_life = 4.0
        weights = 0.5 ** (i / half_life)

        values = recent["admissions"].values.astype(float)

        # Weighted average
        forecast = float(np.sum(weights * values) / np.sum(weights))

    # Ensure finite and nonnegative
    forecast = max(0.0, forecast)
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write prediction
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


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
