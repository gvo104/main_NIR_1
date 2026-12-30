# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Texas influenza hospital admissions.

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
- 2022-10-01,129
- 2022-10-08,225
- 2022-10-15,311
- 2024-04-13,208
- 2024-04-20,190
- 2024-04-27,150

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n074. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n036-d000", "hypothesis": "For the 28 origins whose latest released observation is 14 days before target_end_date, current-season admissions carry the most recent level and should often beat a static prior-year week. Using the median of the last three released values gives a stable short-horizon estimate; long-lag origins fall back to the seasonal analogue. Expected effect: lower MAE on short-lag origins and fewer repeated predictions.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv; keep rows with date <= issue_date and sort by date. If empty, prediction=0. Let last_date be max date. If (target_end_date - last_date).days <= 14, take the last min(3, len(df)) rows and set prediction to their median; if fewer than 3, use the available values. Else compute d0=target_end_date-364 days; if exact row exists use its admissions. Else find prev row date<d0 and next row date>d0 within 7 days; if both exist and the day denominator is nonzero, linearly interpolate; if denominator is zero, use the mean of rows at that date; if only one side exists, use that row; if none within 7 days, use mean of last min(4,len(df)). Clamp to finite nonnegative and write ./working/prediction.json.", "rationale": "The released validation facts show 28 of 35 origins have a 14-day lag, while the parent code predicts from target_end_date - 364 days regardless of that gap. The fixed short_lag case contains recent 2024-11-09 value 182 versus 52-week 2023-11-25 value 534, showing recent current-season information is discarded.", "title": "Lag-aware recent-season median for 14-day lag origins", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"], "expected": "Short-lag branch triggers because 2024-11-23 is 14 days after 2024-11-09; prediction is median(63, 95, 182) = 95.0."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 470.77142857142854. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Exact 52-Week Single-Week Analogue for weekly Texas influenza hospital admissions.

Mechanism: The primary signal is annual seasonality. Instead of averaging across
a ±14-day window (which mixes weeks at different points on the seasonal curve and
introduces systematic bias during steep rises or declines), we use the single
observation closest to the exact 52-week analogue date.

Steps:
1. Compute d0 = target_end_date - 364 days (exactly 52 weeks prior).
2. Search for a row where date == d0 exactly. If found, prediction = that row's admissions.
3. If no exact match, find the row minimizing |date - d0| subject to |date - d0| <= 7 days.
   If found, prediction = that row's admissions.
4. If no row within 7 days, fallback to the mean of the last min(4, len(df)) admissions values.
5. If history is empty, predict 0.
6. Clamp prediction to be finite and nonnegative.

Applicability: Best when the history contains an observation from the same season
approximately one year prior to the target date. Using a single week avoids the
bias introduced by averaging weeks at different seasonal phases, which the parent
(±14-day window) suffers from during steep seasonal transitions.

Material deviation: None. The implementation follows the planner instructions exactly.
"""

import json
import math
import os
from datetime import datetime, timedelta

import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")
    issue_date = datetime.strptime(task["issue_date"], "%Y-%m-%d")

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Defensive filter: only use rows on or before issue_date
    df = df[df["date"] <= pd.Timestamp(issue_date)].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        # Compute the 52-week analogue date (364 days = exactly 52 weeks)
        d0 = pd.Timestamp(target_end_date - timedelta(days=364))

        # Step 1: Look for exact match
        exact_mask = df["date"] == d0
        if exact_mask.any():
            prediction = float(df.loc[exact_mask, "admissions"].iloc[0])
        else:
            # Step 2: Find closest row within 7 days
            date_diff = (df["date"] - d0).dt.days.abs()
            mask_7 = date_diff <= 7

            if mask_7.any():
                # Among rows within 7 days, pick the one with minimum distance
                candidates = df[mask_7]
                candidate_diffs = (candidates["date"] - d0).dt.days.abs()
                best_idx = candidate_diffs.idxmin()
                prediction = float(df.loc[best_idx, "admissions"])
            else:
                # Step 3: Fallback to mean of last 4 observations (or fewer)
                last_n = min(4, len(df))
                prediction = float(df["admissions"].tail(last_n).mean())

    # Ensure prediction is finite and nonnegative
    if not math.isfinite(prediction) or prediction < 0:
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
