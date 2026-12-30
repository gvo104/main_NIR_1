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

sample_id: n052. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n025-d000", "hypothesis": "When the target is only 14-28 days ahead, week-to-week persistence is the strongest available signal; predicting with the last published admission value instead of a 70/30 two-week blend should reduce MAE on the 28 short-lag validation origins.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv; sort by date and create ./working if needed. If the history is empty, write 0.0. Let last_date and last be the final row and n be the row count. Compute gap_days = (target_end_date - last_date).days. If gap_days <= 28, set prediction = last; if n == 1, prediction = last. If gap_days > 28, preserve the parent long-lag behavior: prediction = mean of the last min(8, n) admissions, with n >= 1 in that branch so the denominator is nonzero. Clamp prediction to at least 0.0 and write the prediction key as a finite number to ./working/prediction.json.", "rationale": "Ancestor n000 persistence baseline (MAE 407.74) and n004 lag-adaptive persistence (416.54) both outperform the parent (466.11), while seasonal-only n001 is much worse (667.29); this supports recent persistence over the parent's 0.7/0.3 blend for the dominant short-lag origins.", "title": "Short-lag persistence", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02"], "expected": "For short_lag, last_date 2024-11-09 has gap 14 to 2024-11-23, so the short-lag branch is taken and prediction is 347.0, the admissions value on 2024-11-09, not the parent 0.7*347 + 0.3*101 blend."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}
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
