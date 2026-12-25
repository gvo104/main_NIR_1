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

sample_id: n043. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n020-d001", "hypothesis": "During seasonal onset or decline, the direction and magnitude of recent change (momentum) provides information beyond the current level. A small additive momentum term (alpha * delta) captures the trend direction without the overshoot risk of a full linear trend. Expected benefit when the series is in a clear monotonic run (onset or decline) at short horizons.", "implementation_instructions": "1. Read history.csv and task.json as in the parent. 2. For w <= 4 (short lag branch) and n >= 2: let last_val = df['admissions'].iloc[-1], prev_val = df['admissions'].iloc[-2]. Compute delta = last_val - prev_val. Set alpha = 0.3. prediction = last_val + alpha * delta. 3. Fallback: if n < 2, use persistence (last_val). 4. Clip to >= 0 and write to ./working/prediction.json. 5. The long-lag branch (w > 4) remains unchanged from the parent (latest-season analogue). 6. The alpha constant is fixed at 0.3; no fitting is performed to keep the method simple and deterministic.", "rationale": "In the short_lag fixed input, the last 6 observations show a clear upward trend: 287, 261, 548, 1070, 1440, 2516. The last two weeks increased by 1076 (75% growth). Pure persistence (2516) assumes the level is stable, but the recent trajectory suggests the next week will be higher. The linear trend approach (n003, MAE 6424) failed because it was applied to all origins including long-lag; restricting a mild momentum term to short-lag only avoids that failure mode.", "title": "Momentum-adjusted persistence for short lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02"], "expected": "Prediction should be 2516 + 0.3*(2516-1440) = 2516 + 322.8 = 2838.8, which is higher than pure persistence (2516) reflecting the upward momentum from week 44 to week 45."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6235.571428571428. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Persistence for short lag and latest-season analogue for long lag.

Mechanism:
- Read history.csv and task.json; sort by date.
- Let n = len(df), last_date = df['date'].iloc[-1], last_val = df['admissions'].iloc[-1].
- If n == 0: prediction = 0.
- If n == 1: prediction = last_val.
- Else compute w = (target_end_date - last_date).days / 7.0.
- If w <= 4: prediction = last_val (persistence; lower variance than OLS trend for short horizons).
- If w > 4: determine target ISO week number from target_end_date.
  For each distinct calendar year present in history in descending order:
    Compute the Saturday of that ISO week in that year.
    Find the closest history date to that Saturday.
    If within 7 days, select that admissions value and stop.
  If no candidate found, fallback to median of admissions in the same calendar month
  as target_end_date if any, else overall median.
- Clip to >= 0. Write finite JSON to ./working/prediction.json.

Deviation from parent:
1. Short lag: use persistence (last value) instead of 6-week OLS trend. The hypothesis
   is that for target_lag_days ~ 14 (w ~ 2), the latest level is a lower-variance forecast.
2. Long lag: use only the most recent matching year (latest-season analogue) instead of
   averaging across all matching years. This avoids diluting the forecast with older,
   potentially less representative seasons. The most recent completed season is the most
   relevant analogue when the target is 161-203 days ahead.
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
            # Persistence: use last observed value (lower variance than trend for short lag)
            prediction = last_val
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
