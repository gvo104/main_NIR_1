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

sample_id: n075. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n036-d001", "hypothesis": "The parent's nearest-within-7-days fallback can assign the same observed week to adjacent target dates when a 7-day gap surrounds the 52-week analogue date, producing repeated predictions. Linearly interpolating between the released weeks immediately before and after d0 preserves the successful seasonal mechanism while making missing-date estimates date-specific.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv; keep rows with date <= issue_date and sort by date. If empty, prediction=0. Compute d0=target_end_date-364 days. If a row has date == d0, prediction=that admissions. Else find prev row date<d0 and next row date>d0, both within 7 days of d0. If both exist and (next_date - prev_date).days > 0, prediction=prev_val+(next_val-prev_val)*(d0-prev_date).days/(next_date-prev_date).days. If denominator is zero, use the mean of admissions at that date. If only one side exists, use that row. If none within 7 days, use mean of last min(4,len(df)). Clamp to finite nonnegative and write ./working/prediction.json.", "rationale": "The planning diagnostic for ancestor n002 is repeated_predictions, the released history has a largest calendar gap of 7 days, and the parent source uses a single nearest row when the exact 52-week date is absent.", "title": "Interpolated 52-week analogue for missing seasonal weeks", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27"], "expected": "Exact 52-week branch triggers because 2024-11-16 minus 364 days is 2023-11-18; prediction is 373.0, not the recent 2024-04-27 value 150."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 339}, {"date": "2024-03-30", "admissions": 301}, {"date": "2024-04-06", "admissions": 247}, {"date": "2024-04-13", "admissions": 208}, {"date": "2024-04-20", "admissions": 190}, {"date": "2024-04-27", "admissions": 150}], "calendar_rows": [{"date": "2023-11-18", "admissions": 373}, {"date": "2023-04-29", "admissions": 110}]}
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
