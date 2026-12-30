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

sample_id: n081. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n039-d001", "hypothesis": "For gaps > 28 (161-203 days), recent rows are from a different seasonal phase. Averaging all available same month/week-of-month weeks across years should stabilize the long-gap analogue and lower MAE on the 7 long-lag origins by reducing single-year flu-severity noise.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse date; write ./working/prediction.json. If history is empty or has no finite admissions, output 0.0. Sort by date and compute gap from last_date to target_end_date. If gap <= 28: retain parent short branch: EWMA of last up to 3 rows with weights oldest-to-newest 1,2,4; n=1 last, n=2 (v1+2v2)/3, n>=3 (v1+2v2+4v3)/7. If gap > 28: M=target month, W=ceil(day/7); select all rows with month==M and wom==W. If matches nonempty, prediction = mean(matches.admissions) with denominator len(matches) > 0. If no matches, choose the closest row to target_end_date - 364 days within +/-14 days; if none, overall mean of finite admissions. Ensure finite and max(0, prediction). Do not impute future rows.", "rationale": "n039 changed the long branch from the n008/n018 multi-year same-period average to most-recent-year only, and MAE rose from 491.28 to 504.53. The long_lag input contains an available same-period row, 2023-11-18 with admissions 652, confirming the seasonal branch is exercisable at issue date.", "title": "Long-gap multi-year same-period seasonal", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27"], "expected": "gap = (2024-11-16 - 2024-04-27).days = 203 > 28; month=11, wom=ceil(16/7)=3; 2023-11-18 (652) is a match, so the multi-year mean branch runs. If it is the only match, output=652; otherwise output is the mean of all matches, including 652."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 504.53469387755104. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Lag-aware hybrid with exponentially weighted recent average for short gap
and most-recent-year seasonal match for long gap.

Mechanism:
- Compute gap = (target_end_date - last_observation_date).days
- If gap <= 28: use an exponentially weighted average of the last min(3, n)
  observations. Weights [1, 2, 4] are assigned from oldest to newest among
  the selected observations, so the most recent value gets the highest weight
  while still smoothing single-week spikes.
  - n >= 3: prediction = (v1*1 + v2*2 + v3*4) / 7
  - n == 2: prediction = (v1*1 + v2*2) / 3
  - n == 1: prediction = v1
  - n == 0: prediction = 0.0
- If gap > 28: the series is in a different seasonal phase, so a
  same-period-last-year signal is needed. Find all history rows matching
  (month == target_month) AND (week_of_month == target_wom) where
  week_of_month = ceil(day_of_month / 7). Then filter to keep only rows
  from the maximum year present in the matches. Prediction = mean of
  recent_matches['admissions'] (typically a single value).
  Fallback: if no matches exist after the year filter (should not happen if
  original matches were non-empty, but guard anyway), fall through to the
  closest-to-364-days logic, then overall mean.

Deviation from parent: In the long-gap branch, instead of averaging all
same-period matches across all years, we anchor to the most recent year's
observation. This is based on the hypothesis that influenza season patterns
shift year to year due to strain evolution and population immunity changes,
making the most recent year's same-period observation a more relevant
predictor than a multi-year average that dilutes the signal with older,
less comparable seasons.

Fallback: if history is empty, output 0.0. Ensure prediction is finite and
nonnegative.
"""

import json
import math
import os
import pandas as pd


def week_of_month(day_of_month):
    """Compute week-of-month as ceil(day_of_month / 7)."""
    return math.ceil(day_of_month / 7)


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])

    # Fallback: if history is empty, output 0.0
    if df.empty:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Compute gap between last observation and target end date
    last_obs_date = df["date"].iloc[-1]
    gap = (target_end_date - last_obs_date).days

    if gap <= 28:
        # Exponentially weighted average of last min(3, n) observations
        n = len(df)
        if n == 0:
            prediction = 0.0
        elif n == 1:
            prediction = float(df["admissions"].iloc[-1])
        elif n == 2:
            v1 = float(df["admissions"].iloc[-2])
            v2 = float(df["admissions"].iloc[-1])
            prediction = (v1 * 1 + v2 * 2) / 3.0
        else:
            v1 = float(df["admissions"].iloc[-3])
            v2 = float(df["admissions"].iloc[-2])
            v3 = float(df["admissions"].iloc[-1])
            prediction = (v1 * 1 + v2 * 2 + v3 * 4) / 7.0
    else:
        # Seasonal branch: same-period-last-year signal
        M = target_end_date.month
        W = week_of_month(target_end_date.day)

        # Add month and week-of-month columns to history
        df["month"] = df["date"].dt.month
        df["dom"] = df["date"].dt.day
        df["wom"] = df["dom"].apply(week_of_month)

        # Find all rows matching target month and week-of-month
        matches = df[(df["month"] == M) & (df["wom"] == W)]

        if len(matches) > 0:
            # Filter to keep only rows from the maximum year present in matches
            max_year = matches["date"].dt.year.max()
            recent_matches = matches[matches["date"].dt.year == max_year]

            if len(recent_matches) > 0:
                prediction = float(recent_matches["admissions"].mean())
            else:
                # Guard: should not happen if matches was non-empty, but fall through
                annual_date = target_end_date - pd.Timedelta(days=364)
                candidates = df[
                    (df["date"] >= annual_date - pd.Timedelta(days=14))
                    & (df["date"] <= annual_date + pd.Timedelta(days=14))
                ]
                if len(candidates) > 0:
                    closest_idx = (candidates["date"] - annual_date).abs().idxmin()
                    prediction = float(df.loc[closest_idx, "admissions"])
                else:
                    prediction = float(df["admissions"].mean())
        else:
            # No matches at all: closest to 364 days
            annual_date = target_end_date - pd.Timedelta(days=364)
            candidates = df[
                (df["date"] >= annual_date - pd.Timedelta(days=14))
                & (df["date"] <= annual_date + pd.Timedelta(days=14))
            ]
            if len(candidates) > 0:
                closest_idx = (candidates["date"] - annual_date).abs().idxmin()
                prediction = float(df.loc[closest_idx, "admissions"])
            else:
                prediction = float(df["admissions"].mean())

    # Ensure finite and nonnegative
    if not math.isfinite(prediction):
        prediction = float(df["admissions"].mean())
    prediction = max(0.0, prediction)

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
