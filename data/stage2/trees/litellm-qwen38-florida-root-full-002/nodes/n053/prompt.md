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

sample_id: n053. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n025-d001", "hypothesis": "For targets more than 28 days ahead, an 8-week trailing mean mixes older weeks and can dilute the most current level; using the latest observation as the long-lag persistence estimate should reduce MAE on the 7 long-lag origins when the recent level is closer than the smoothed 8-week mean.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv; sort by date and create ./working if needed. If the history is empty, write 0.0. Let last_date and last be the final row and n be the row count. Compute gap_days = (target_end_date - last_date).days. If gap_days <= 28, preserve the parent short-lag behavior: prediction = 0.7*last + 0.3*second_last, or last if n == 1. If gap_days > 28, set prediction = last instead of the parent mean of the last min(8, n) admissions. Clamp prediction to at least 0.0 and write the prediction key as a finite number to ./working/prediction.json. The modified branch has no denominator; the preserved short branch uses only existing rows.", "rationale": "Ancestor n000 latest-observation persistence (407.74) outperforms the parent's 8-week long-lag mean (466.11), and the released long_lag recent series moves from 428 to 266, so an 8-week mean can overstate the latest level; this makes a shorter persistence window a supported refinement.", "title": "Long-lag latest-level persistence", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2024-04-20"], "expected": "For long_lag, last_date 2024-04-27 has gap 203 to 2024-11-16, so the modified long-lag branch is taken and prediction is 266.0, the admissions value on 2024-04-27, not the parent trailing 8-week mean."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 466.11357142857145. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Two-week blend for short-lag origins: weekly Florida influenza hospital admissions.

Mechanism:
1. Read task.json for target_end_date; read history.csv, sort by date.
2. If history empty, write 0.0 and exit.
3. Compute last_obs_date, last_obs, gap_days = (target_end_date - last_obs_date).days.
4. If gap_days <= 28 and n >= 2: forecast = 0.7 * last_obs + 0.3 * second_last_obs.
5. If gap_days <= 28 and n == 1: forecast = last_obs.
6. If gap_days > 28: forecast = mean of last min(8, n) observations.
7. Clamp forecast to max(0.0, forecast).
8. Write {"prediction": forecast} to ./working/prediction.json.

Rationale:
For short-lag origins, the most recent observation carries a strong persistence signal,
but single-week spikes or dips can lead to over/under-estimation. Blending 70% of
the most recent week with 30% of the prior week provides a conservative hedge while
still being dominated by the latest observation. For long-lag origins, using the
mean of the last 8 observations smooths over recent volatility and provides a
reasonable central tendency estimate when the target is far in the future.

Deviation from parent: The parent used pure persistence for short-lag and
max(last_obs, annual_analogue) for long-lag. This implementation uses a 70/30
blend for short-lag and a trailing 8-week mean for long-lag, following the
selected planner direction n011-d001.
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
    last_obs_date = df.iloc[-1]["date"]
    last_obs = float(df.iloc[-1]["admissions"])
    gap_days = (target_end_date - last_obs_date).days

    if gap_days <= 28:
        if n >= 2:
            second_last_obs = float(df.iloc[-2]["admissions"])
            forecast = 0.7 * last_obs + 0.3 * second_last_obs
        else:
            forecast = last_obs
    else:
        # Long lag: mean of last min(8, n) observations
        window = min(8, n)
        forecast = float(df["admissions"].iloc[-window:].mean())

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
