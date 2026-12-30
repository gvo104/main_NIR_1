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

sample_id: n051. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n024-d001", "hypothesis": "For long-lag origins, the last observation (late-spring, end-of-season) modestly underestimates the November target because flu admissions rise from spring into winter. A heavily damped (15%) year-over-year seasonal delta, applied only when positive, nudges the forecast upward without the large overshoot seen with the raw annual analogue or the 8-week mean.", "implementation_instructions": "1. Read ./input/task.json for target_end_date; read ./input/history.csv, parse dates, sort ascending. 2. If empty, write 0.0 and exit. 3. Compute gap_days = (target_end_date - last_obs_date).days. 4. If gap_days <= 28: forecast = last_obs (persistence). 5. If gap_days > 28: a) analogue_date = target_end_date - 364 days; b) same_week_ly_date = last_obs_date - 364 days; c) Search history for exact date matches. If both found: seasonal_delta = analogue_value - same_week_ly_value; forecast = last_obs + 0.15 * max(0.0, seasonal_delta). If either date not found in history: forecast = last_obs (fallback to persistence). 6. Clamp forecast = max(0.0, forecast). 7. Write {\"prediction\": forecast} to ./working/prediction.json.", "rationale": "The parent's 8-week mean (MAE 418.57) and n004's raw annual analogue (MAE 416.54) both overshoot relative to pure persistence (407.74) on long-lag origins, indicating the true November values sit between the spring level and the peak-season analogue. A 15% damped adjustment lands in this intermediate zone with less variance than the 8-week mean.", "title": "Damped seasonal nudge for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "prediction equals 266 + 0.15*(652-137) = 343.25, using last_obs=266, analogue=652 at 2023-11-18, same-week-last-year=137 at 2023-04-29"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}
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
