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

sample_id: n005. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n001-d001", "hypothesis": "During active flu seasons, admissions follow a directional trajectory (rising toward peak or declining after peak). A linear trend fitted to the last 6 observations and extrapolated one week forward captures this direction, outperforming both a flat recent average and the 52-week-ago value during trending periods. For long-lag origins where recent data is from a different season, fall back to seasonal naive.", "implementation_instructions": "1. Read ./input/task.json to get target_end_date. Read ./input/history.csv, sort by date. Compute target_lag_days = (target_end_date - last_observation_date).days.\n2. If target_lag_days <= 28 and len(df) >= 3: take the last 6 observations (or fewer if available, minimum 3). Assign x = 0, 1, 2, ..., n-1 and y = admissions. Fit OLS linear regression y = a + b*x. Predict at x = n (one step beyond the last observation). prediction = max(0, a + b*n).\n3. If target_lag_days > 28: use the parent's seasonal naive (52 weeks ago with ±14 day tolerance, fallback to day-of-year matching).\n4. Fallback: if fewer than 3 rows available, use mean of all rows. Clip to nonnegative, ensure finite. Write to ./working/prediction.json.", "rationale": "The short_lag recent rows show a clear upward trajectory (30, 30, 70, 130, 89, 142 over 6 weeks), indicating the season is actively rising. A flat average (~108) would under-predict the next week's value, while a trend extrapolation (~178) better reflects the momentum. The parent's seasonal value of 459 from last year is far from the current trajectory.", "title": "Short-lag linear trend extrapolation", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "target_lag_days=14 ≤ 28, trend branch taken. Six points (30,30,70,130,89,142) give slope≈22.8, intercept≈41.6, so prediction at x=6 ≈ 178. Expected prediction > 120 (above the flat mean of 108), reflecting the upward trend, and well below the seasonal value of 459."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 896.8571428571429. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal Naive: Same Week Last Year

Mechanism: Forecast for target_end_date equals the admissions value observed
52 weeks (364 days) prior, found by calendar-date alignment in history.csv.

Applicability: Works for both short-lag and long-lag origins because it only
requires one prior-year observation at the matching seasonal position.

Fallbacks:
- If no row within ±14 days of target_minus_52w: mean of nearest rows on either side.
- If history has fewer than 53 rows: mean of rows whose day-of-year is within
  ±10 days of target's day-of-year (with year wrap-around).

No material deviation from the planner direction.
"""

import json
import os
import numpy as np
import pandas as pd
from datetime import timedelta


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Compute the date 52 weeks before target
    target_minus_52w = target_end_date - timedelta(days=364)

    if len(df) >= 53:
        # Main path: find the row closest to target_minus_52w
        date_diff_days = (df["date"] - target_minus_52w).dt.days.abs()
        closest_idx = date_diff_days.idxmin()
        closest_diff = int(date_diff_days.loc[closest_idx])

        if closest_diff <= 14:
            prediction = float(df.loc[closest_idx, "admissions"])
        else:
            # No row within ±14 days: use mean of nearest rows on either side
            before = df[df["date"] < target_minus_52w]
            after = df[df["date"] > target_minus_52w]

            if len(before) > 0 and len(after) > 0:
                val_before = float(before.iloc[-1]["admissions"])
                val_after = float(after.iloc[0]["admissions"])
                prediction = (val_before + val_after) / 2.0
            elif len(before) > 0:
                prediction = float(before.iloc[-1]["admissions"])
            elif len(after) > 0:
                prediction = float(after.iloc[0]["admissions"])
            else:
                # All rows on one side (shouldn't happen given data spans)
                prediction = float(df["admissions"].mean())
    else:
        # Fallback for short history: day-of-year matching with wrap-around
        target_doy = target_end_date.dayofyear
        df_doy = df["date"].dt.dayofyear
        doy_diff = (df_doy - target_doy).abs()
        doy_diff_wrapped = np.minimum(doy_diff, 365 - doy_diff)

        mask = doy_diff_wrapped <= 10
        if mask.sum() > 0:
            prediction = float(df.loc[mask, "admissions"].mean())
        else:
            # No rows within ±10 days of target day-of-year
            prediction = float(df["admissions"].mean())

    # Enforce nonnegative and finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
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
