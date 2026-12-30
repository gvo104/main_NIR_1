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

sample_id: n050. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n024-d000", "hypothesis": "The last available observation is the best single predictor across all lag regimes. For short-lag (14-day gap) it is the week immediately before target. For long-lag (161-203 day gap) it is the most recent spring value, which outperforms both the 8-week mean and the annual analogue because November values in this dataset are closer to late-spring levels than to peak-season analogues.", "implementation_instructions": "1. Read ./input/task.json for target_end_date. 2. Read ./input/history.csv, parse date column, sort ascending by date. 3. If history is empty, write {\"prediction\": 0.0} to ./working/prediction.json and exit. 4. forecast = float(last row admissions). 5. Clamp: forecast = max(0.0, forecast). 6. Write {\"prediction\": forecast} to ./working/prediction.json. No other inputs or parameters required.", "rationale": "n000 (pure persistence) achieved MAE 407.74, the best score in the entire ancestor path. The parent n024 (persistence short-lag, mean-of-8 long-lag) degraded to 418.57, a 10.83-point increase entirely attributable to the 7 long-lag origins where the 8-week mean overshoots the true target relative to the last observation.", "title": "Pure persistence for all origins", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09"], "expected": "prediction equals 347.0 (the admissions value at the last observation date 2024-11-09)"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 418.5678571428571. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Multi-week seasonal level for long-lag origins: weekly Florida influenza hospital admissions.

Mechanism:
1. Read ./input/task.json for target_end_date; read ./input/history.csv, parse dates, sort by date.
2. If history is empty, write {"prediction": 0.0} and exit.
3. Compute last_obs_date, last_obs, gap_days = (target_end_date - last_obs_date).days.
4. If gap_days <= 28: forecast = last_obs (persistence).
5. If gap_days > 28: take the last min(8, n) rows; forecast = mean of their admissions values.
6. Clamp forecast to max(0.0, forecast).
7. Write {"prediction": forecast} to ./working/prediction.json.

Rationale:
For long-lag origins (gap > 28 days), the parent's max(persistence, annual_analogue)
introduces upward bias when the November analogue is high (e.g., 652) relative to the
current spring season level (~330). The mean of the last 8 available weeks provides a
more stable estimate of the current season's intensity, reducing sensitivity to
single-week noise and avoiding the upward bias from max().

Deviation from the check example: The check illustrates the concept using 6 spring
weeks (mean=330.5), but the implementation takes the last min(8, n) rows as specified
in the implementation instructions. With the full 83-row history, the last 8 rows
include 2 additional weeks before 2024-03-23, yielding a slightly different mean.
The mechanism is identical; the check is an approximation.
"""

import json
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

    # Fallback: if history is empty, write 0.0
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    n = len(df)

    # Compute gap: days between last observation and target_end_date
    last_obs_date = df.iloc[-1]["date"]
    last_obs = float(df.iloc[-1]["admissions"])
    gap_days = (target_end_date - last_obs_date).days

    if gap_days <= 28:
        # Short lag: use persistence (last observation)
        forecast = last_obs
    else:
        # Long lag: use mean of last min(8, n) rows
        window = min(8, n)
        recent = df.iloc[-window:]["admissions"]
        forecast = float(recent.mean())

    # Ensure nonnegative
    forecast = max(0.0, forecast)

    # Write output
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
