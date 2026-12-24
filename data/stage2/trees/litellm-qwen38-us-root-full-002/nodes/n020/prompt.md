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

sample_id: n020. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n009-d000", "hypothesis": "When target_lag_days is 14, the latest released level is a lower-variance forecast than a six-week OLS trend. When target is 161-203 days ahead, the same ISO week from the most recent completed season is a more relevant seasonal analogue than an unweighted multi-year mean. This should reduce MAE on the 28 short-lag origins and improve long-lag origins when the previous year is representative.", "implementation_instructions": "Read ./input/history.csv and ./input/task.json; sort by date. Let n, last_date, last_val. If n==0 write 0. If n==1 write last_val. Else w=(target_end_date-last_date).days/7. If w<=4: prediction=last_val. If w>4: get target ISO week. For each calendar year present in history in descending order, compute the Saturday of that ISO week (Monday of ISO week 1 + (week-1) weeks + 5 days). Find the closest history date; if within 7 days, select that admissions value and stop. If no candidate exists, fallback to the median of admissions in the same calendar month as target_end_date if any, else overall median. Clip to >=0 and write finite JSON to ./working/prediction.json. Use only available rows; no future data.", "rationale": "The fixed long_lag case provides 2023-11-18,3422 for target 2024-11-16 while the history also contains earlier years, so an unweighted multi-year average can dilute the latest available seasonal analogue.", "title": "Persistence for short lag and latest-season analogue for long lag", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27"], "expected": "w=(2024-11-16-2024-04-27).days/7 approx 29 > 4; descending years: 2024 has no row within 7 days of 2024-11-16, but 2023-11-18 is within 0 days, so the latest-season analogue selects 3422 and prediction=3422."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6730.153741496599. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Multi-year same-week average for long-lag origins in weekly US influenza hospital admissions.

Mechanism:
- Read history.csv and task.json.
- Compute w = (target_end_date - last_obs_date).days / 7.0.
- If n >= 2 and w <= 4: fit OLS on last min(6, n) observations, extrapolate to target, clip >= 0 (short-lag linear trend, same as parent).
- If n >= 2 and w > 4: determine target ISO week number from target_end_date. For each distinct calendar year Y present in the history dates, compute candidate_date = the Saturday in ISO week (target_week) of year Y. Find the row in history whose date is closest to candidate_date, but only include it if within 7 days. prediction = mean of collected values.
- Fallback: if fewer than 1 value collected, use the overall median of history admissions.
- Clip to >= 0. If n == 1: use that value. If n == 0: prediction = 0.0.

Deviation from instructions: A 7-day proximity threshold is added to exclude years where no observation exists near the target ISO week (e.g., the current year when history ends well before the target date). Without this, the "closest row" for a missing year would be hundreds of days away, contaminating the average with an irrelevant value.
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
    last_obs_date = df["date"].iloc[-1]

    w = (target_end_date - last_obs_date).days / 7.0

    if n >= 2 and w <= 4:
        # Linear trend on last min(6, n) observations
        m = min(6, n)
        y = df["admissions"].iloc[-m:].values.astype(float)
        x = np.arange(m, dtype=float)

        x_mean = x.mean()
        y_mean = y.mean()
        ss_xx = np.sum((x - x_mean) ** 2)
        ss_xy = np.sum((x - x_mean) * (y - y_mean))

        b = ss_xy / ss_xx
        a = y_mean - b * x_mean

        x_target = (m - 1) + w
        prediction = a + b * x_target
        prediction = max(0.0, prediction)

    elif n >= 2 and w > 4:
        # Multi-year same-week average
        target_iso = target_end_date.isocalendar()
        target_week = target_iso[1]  # ISO week number

        # Get distinct calendar years present in history
        years = sorted(df["date"].dt.year.unique())

        values = []
        for year in years:
            candidate = saturday_of_iso_week(int(year), target_week)
            candidate_ts = pd.Timestamp(candidate)

            # Find closest row in history
            diffs = (df["date"] - candidate_ts).abs()
            min_diff = diffs.min()

            # Only include if within 7 days (one week) of the target Saturday
            if min_diff <= pd.Timedelta(days=7):
                idx = diffs.idxmin()
                values.append(float(df["admissions"].iloc[idx]))

        if len(values) >= 1:
            prediction = float(np.mean(values))
        else:
            # Fallback: overall median of all admissions
            prediction = float(df["admissions"].median())

        prediction = max(0.0, prediction)

    elif n == 1:
        prediction = float(df["admissions"].iloc[0])

    else:
        prediction = 0.0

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
