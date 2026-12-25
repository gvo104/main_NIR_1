# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly California influenza hospital admissions.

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
- 2022-10-01,68
- 2022-10-08,92
- 2022-10-15,87
- 2024-04-13,178
- 2024-04-20,154
- 2024-04-27,151

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n017. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n007-d001", "hypothesis": "For origins with 161-203 day gaps, recent spring observations do not cover the target flu-season week, so the exact same-week-last-year observation is the strongest released seasonal signal; checking the exact weekly calendar date before any ±14-day averaging should give a stable long-horizon anchor, while a short-lag recent fallback avoids forcing seasonal persistence at 14-day origins.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv. Parse dates, sort by date, and retain rows with date <= min(issue_date, target_end_date). If no rows remain, write 0.0. Compute lag_days as target_end_date minus the maximum retained date. If lag_days <= 28, write the admission value of the latest retained row. Otherwise set target_ly = target_end_date - 364 days; if any retained row has date exactly equal to target_ly, write the median of its admissions. If no exact date exists, collect retained rows within 14 days of target_ly and write their median; if that set is empty, write the admission value of the retained row closest to target_ly. Use deterministic operations, clamp nonfinite or negative results to 0.0, and use no division, so an empty set never creates a zero denominator.", "rationale": "The fixed long_lag case has target_lag_days 203, latest row 2024-04-27 with admissions 151, and calendar row 2023-11-18 with admissions 360, which is exactly target_end_date minus 364 days and could be diluted by the parent's multi-week average.", "title": "Exact same-week-last-year anchor with recent fallback", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27"], "expected": "lag_days=203 selects the seasonal branch; target_ly is 2023-11-18, the exact anchor is present with admissions 360, so prediction is 360.0."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 900.3257142857143. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Multi-Week Seasonal Average for weekly California influenza hospital admissions.

Mechanism: Compute the same-week-last-year date (target_end_date - 364 days).
Collect all observations whose date falls within ±14 days of that date and
take their mean as the forecast. If no observations fall in the window, fall
back to the single closest observation to the same-week-last-year date.

Applicability: Works for both short-lag and long-lag origins. By averaging
multiple nearby weeks, it reduces the stochastic noise of a single-week
seasonal anchor, producing a more stable forecast without biasing the
seasonal level.

Deviation: None from the stated plan.
"""

import json
import os

import numpy as np
import pandas as pd


def write_prediction(pred):
    """Write the forecast to the required output file."""
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": pred}, f)


def main():
    # --- Read inputs ---
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    # --- Edge case: empty history ---
    if n == 0:
        write_prediction(0.0)
        return

    # --- Edge case: fewer than 3 rows ---
    if n < 3:
        pred = float(df["admissions"].mean())
        pred = max(0.0, pred)
        write_prediction(pred)
        return

    # --- Main mechanism: multi-week seasonal average ---
    target_ly = target_end_date - pd.Timedelta(days=364)
    window_start = target_ly - pd.Timedelta(days=14)
    window_end = target_ly + pd.Timedelta(days=14)

    mask = (df["date"] >= window_start) & (df["date"] <= window_end)
    in_window = df[mask]

    if len(in_window) >= 1:
        pred = float(in_window["admissions"].mean())
    else:
        # Fallback: single closest observation to target_ly
        diffs = (df["date"] - target_ly).abs()
        idx = diffs.idxmin()
        pred = float(df["admissions"].iloc[idx])

    # --- Ensure finite and nonnegative ---
    pred = float(pred)
    if not np.isfinite(pred):
        pred = 0.0
    pred = max(0.0, pred)

    write_prediction(pred)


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
