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

sample_id: n041. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n019-d001", "hypothesis": "Averaging all observations from the same calendar month in the most recent year captures that year's seasonal intensity using multiple data points (more robust than a single week) while remaining current (more responsive than multi-year averaging). Expected to perform comparably to or better than multi-year month+week when flu intensity shifts between consecutive seasons.", "implementation_instructions": "Read task.json for target_end_date and history.csv. Compute gap = (target_end_date - last_observation_date).days. If gap <= 28: prediction = last observation's admissions (persistence, unchanged). If gap > 28: M = target_end_date.month, Y = target_end_date.year - 1. Filter history to rows where month==M and year==Y. If count > 0: prediction = mean of those admissions. Else (zero denominator, no observations in that month/year): fall back to multi-year month+week average (compute W=ceil(day/7), find all rows with month==M and wom==W, take mean; if zero matches, use overall history mean). If history is empty: prediction = 0.0. Ensure prediction is finite and nonnegative. Write to ./working/prediction.json.", "rationale": "The long_lag case shows November 2023 had elevated values (462, 652, 701 visible in calendar rows) while April 2023 was low (137). Using all November 2023 observations as a group gives a robust estimate of last season's November level without dilution from older, potentially different-intensity seasons.", "title": "Same-month-last-year average for long lag", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27"], "expected": "Gap=203>28 triggers seasonal branch. Target month=11, most recent prior year=2023. All November 2023 rows in history (at least 2023-11-04, 2023-11-11=462, 2023-11-18=652, 2023-11-25=701) are averaged. Prediction equals their mean, expected in range [400, 750] given visible values."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 416.54285714285714. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Same-week-last-year for long lag (n008-d001).

Mechanism:
- Compute gap = (target_end_date - last_observation_date).days
- If gap <= 28: use the last observation's admissions value (persistence).
- If gap > 28: compute annual_date = target_end_date - 364 days.
  Find all history rows within +/-21 days of annual_date.
  If any exist, select the one closest to annual_date and use its admissions value.
  This captures the most recent year's seasonal level without dilution from older seasons.
  Fallback: if no row within +/-21 days, use month+week-of-month average (parent approach).
  If still no match, use overall mean of available history.
- If history is empty, output 0.0.
- Ensure prediction is finite and nonnegative.

Deviation from parent: The parent's month+week-of-month average mixes observations
from multiple years (e.g., both 2022 and 2023 November week-3), which can dilute the
signal when flu intensity differs between years. This implementation prioritizes the
single closest observation to the same-week-last-year date, which better reflects
current seasonal conditions.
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
        # Persistence: use last observation's admissions value
        prediction = float(df["admissions"].iloc[-1])
    else:
        # Seasonal branch: same-week-last-year
        annual_date = target_end_date - pd.Timedelta(days=364)

        # Find all history rows within +/-21 days of annual_date
        candidates = df[
            (df["date"] >= annual_date - pd.Timedelta(days=21))
            & (df["date"] <= annual_date + pd.Timedelta(days=21))
        ]

        if len(candidates) > 0:
            # Pick the closest observation to the annual date
            closest_idx = (candidates["date"] - annual_date).abs().idxmin()
            prediction = float(df.loc[closest_idx, "admissions"])
        else:
            # Fallback: month + week-of-month average (parent approach)
            M = target_end_date.month
            W = week_of_month(target_end_date.day)

            df["month"] = df["date"].dt.month
            df["dom"] = df["date"].dt.day
            df["wom"] = df["dom"].apply(week_of_month)

            matches = df[(df["month"] == M) & (df["wom"] == W)]

            if len(matches) > 0:
                prediction = float(matches["admissions"].mean())
            else:
                # Further fallback: overall mean of available history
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
