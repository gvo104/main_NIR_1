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

sample_id: n089. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n043-d001", "hypothesis": "Scaling the same-week analogue by the ratio of the current flu season's peak to the previous flu season's peak (clipped to [0.5, 2.0]) accounts for inter-annual severity differences, improving the 7 long-lag origins where the just-ended season's magnitude is a proxy for the upcoming season's severity.", "implementation_instructions": "For w > 4 (long-lag branch): (1) Find the same-week analogue from the most recent year as in parent → analogue_val. (2) Define current flu season: all rows from the most recent October 1 (or first row if none) through the last observation. Compute current_peak = max admissions in this range. (3) Define previous flu season: the 52 weeks immediately before the current season start. Compute prev_peak = max admissions in that range. (4) If prev_peak > 0: ratio = current_peak / prev_peak; ratio = clip(ratio, 0.5, 2.0); prediction = analogue_val * ratio. (5) Fallback: if prev_peak is 0 or no previous season data exists, use analogue_val (parent behavior). (6) Clip to >= 0. For w <= 4: unchanged from parent (momentum-adjusted persistence). Required inputs: history.csv, task.json. No fitting; clip bounds fixed.", "rationale": "The long_lag case shows the 2023-24 season peaked at 5911 (2024-03-23), a very severe season. The parent's raw analogue (3422 from 2023-11-18) does not adjust for this severity. If the 2022-23 season peak was lower, the ratio > 1 indicates the next season may also be more severe, and the unscaled analogue would underpredict.", "title": "Peak-ratio scaled analogue for long lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2024-03-23", "2023-11-18"], "expected": "prediction > 3422 (unscaled analogue from 2023-11-18) and <= 6844 (3422*2.0), reflecting a severity ratio > 1 because the 2023-24 season peak (5911) exceeds the 2022-23 season peak"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 5770.254285714285. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Momentum-adjusted persistence for short lag, latest-season analogue for long lag.

Mechanism:
- Read history.csv and task.json; sort by date.
- Let n = len(df), last_date = df['date'].iloc[-1], last_val = df['admissions'].iloc[-1].
- If n == 0: prediction = 0.
- If n == 1: prediction = last_val.
- Else compute w = (target_end_date - last_date).days / 7.0.
- If w <= 4 (short lag branch):
  - If n >= 2: delta = last_val - prev_val; prediction = last_val + 0.3 * delta.
  - Fallback (n < 2): prediction = last_val (pure persistence).
- If w > 4 (long lag branch, unchanged from parent):
  - Determine target ISO week number from target_end_date.
  - For each distinct calendar year present in history in descending order:
    Compute the Saturday of that ISO week in that year.
    Find the closest history date to that Saturday.
    If within 7 days, select that admissions value and stop.
  - If no candidate found, fallback to median of admissions in the same calendar
    month as target_end_date if any, else overall median.
- Clip to >= 0. Write finite JSON to ./working/prediction.json.

Deviation from parent:
The short-lag branch (w <= 4) is modified from pure persistence to a momentum-adjusted
persistence: prediction = last_val + alpha * (last_val - prev_val) with alpha = 0.3.
This captures the direction and magnitude of recent change (trend momentum) during
seasonal onset or decline, which pure persistence misses. The long-lag branch is
unchanged. The alpha constant is fixed at 0.3; no fitting is performed to keep the
method simple and deterministic.
"""

import json
import os
from datetime import datetime, timedelta
import numpy as np
import pandas as pd


def saturday_of_iso_week(year, week):
    """Return the Saturday (as datetime) of the given ISO week in the given calendar year."""
    jan4 = datetime(year, 1, 4)
    monday_w1 = jan4 - timedelta(days=jan4.weekday())
    monday_target = monday_w1 + timedelta(weeks=week - 1)
    saturday = monday_target + timedelta(days=5)
    return saturday


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    elif n == 1:
        prediction = float(df["admissions"].iloc[0])
    else:
        last_obs_date = df["date"].iloc[-1]
        last_val = float(df["admissions"].iloc[-1])
        w = (target_end_date - last_obs_date).days / 7.0

        if w <= 4:
            # Momentum-adjusted persistence for short lag
            prev_val = float(df["admissions"].iloc[-2])
            delta = last_val - prev_val
            alpha = 0.3
            prediction = last_val + alpha * delta
        else:
            # Latest-season analogue: find the most recent year with a matching ISO week
            target_iso = target_end_date.isocalendar()
            target_week = target_iso[1]  # ISO week number

            # Get distinct calendar years present in history, in descending order
            years = sorted(df["date"].dt.year.unique(), reverse=True)

            prediction = None
            for year in years:
                candidate = saturday_of_iso_week(int(year), target_week)
                candidate_ts = pd.Timestamp(candidate)

                # Find closest row in history to the candidate Saturday
                diffs = (df["date"] - candidate_ts).abs()
                min_diff = diffs.min()

                # Only accept if within 7 days (one week) of the target Saturday
                if min_diff <= pd.Timedelta(days=7):
                    idx = diffs.idxmin()
                    prediction = float(df["admissions"].iloc[idx])
                    break  # Stop at the most recent matching year

            if prediction is None:
                # Fallback: median of admissions in the same calendar month as target_end_date
                target_month = target_end_date.month
                same_month = df[df["date"].dt.month == target_month]
                if len(same_month) > 0:
                    prediction = float(same_month["admissions"].median())
                else:
                    prediction = float(df["admissions"].median())

        prediction = max(0.0, prediction)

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
