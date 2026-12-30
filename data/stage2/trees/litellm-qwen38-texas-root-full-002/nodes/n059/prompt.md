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

sample_id: n059. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n028-d001", "hypothesis": "For long-lag origins, the last observation often sits at the tail of a declining spring season and underestimates the upcoming fall level. The median of the last 6 weekly observations captures a more representative recent level that is less sensitive to the terminal decline. Expected to reduce MAE on long-lag origins relative to pure persistence by providing a higher, more central estimate.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv. Parse dates, sort by date, filter to rows with date <= min(issue_date, target_end_date). If no rows remain, write 0. Compute target_lag_days = (target_end_date - last_date).days. If target_lag_days <= 28: prediction = float(admissions of the last row). If target_lag_days > 28: take the last min(6, len(df)) rows, compute the median of their admissions values, and use that as the prediction. Clip to >= 0. Write to ./working/prediction.json. Fallback: if fewer than 2 rows exist, use the single available observation. If zero rows, prediction = 0.0.", "rationale": "In the long_lag case, the last 6 observations (339, 301, 247, 208, 190, 150) show a clear declining trend from March to April. The last value (150) is the minimum of this window, while the median (227.5) is more central. Since the target is in November (flu season onset), a value closer to the recent central level is more plausible than the tail-end spring minimum.", "title": "Recent median for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2024-03-30", "2024-03-23"], "expected": "prediction equals 227.5, the median of the last 6 observations (150, 190, 208, 247, 301, 339)"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 339}, {"date": "2024-03-30", "admissions": 301}, {"date": "2024-04-06", "admissions": 247}, {"date": "2024-04-13", "admissions": 208}, {"date": "2024-04-20", "admissions": 190}, {"date": "2024-04-27", "admissions": 150}], "calendar_rows": [{"date": "2023-11-18", "admissions": 373}, {"date": "2023-04-29", "admissions": 110}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 529.8. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Short-lag persistence with long-lag seasonal naive for weekly Texas influenza
hospital admissions.

Mechanism:
- Read ./input/task.json and ./input/history.csv.
- Parse dates, sort by date, keep rows with date <= min(issue_date, target_end_date).
- If no rows remain, write 0.
- Compute target_lag_days = (target_end_date - last_date).days.
- If target_lag_days <= 28: prediction = admissions of the last row (persistence).
- If target_lag_days > 28:
  1. anchor = target_end_date - 365 days.
  2. Find nearest row to anchor within 7 days (ties broken by earlier date).
  3. If none, find nearest row within 35 days.
  4. If still none, prediction = median of last min(12, len) rows (or all if fewer).
  5. If a seasonal row is found, prediction = that row's admissions.
- Clip to >= 0 and write finite JSON.

Deviation from parent: The parent used mean of last 3 weeks for short lag.
This implementation uses the single latest observation (persistence) for short lag,
which is more responsive to recent level changes and avoids flattening across
adjacent origins. A 35-day fallback window is added before the median fallback.
"""

import json
import os
from datetime import datetime, timedelta

import pandas as pd


def find_nearest_value(df, anchor_date, max_days):
    """Find the nearest row to anchor_date within max_days.

    Returns the admissions value as float, or None if no row is within max_days.
    Ties are broken by earlier date.
    """
    distances = (df["date"] - anchor_date).abs()
    min_dist = distances.min()
    if min_dist > timedelta(days=max_days):
        return None
    candidates = df[distances == min_dist]
    candidate = candidates.sort_values("date").iloc[0]
    return float(candidate["admissions"])


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = datetime.strptime(task["issue_date"], "%Y-%m-%d")
    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter to rows with date <= min(issue_date, target_end_date)
    cutoff = min(issue_date, target_end_date)
    df = df[df["date"] <= cutoff].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_date).days

        if target_lag_days <= 28:
            # Short lag: persistence (last observation)
            prediction = float(df["admissions"].iloc[-1])
        else:
            # Long lag branch: seasonal naive
            anchor = target_end_date - timedelta(days=365)

            # Try 7-day window first
            seasonal_val = find_nearest_value(df, anchor, max_days=7)

            if seasonal_val is None:
                # Try 35-day window
                seasonal_val = find_nearest_value(df, anchor, max_days=35)

            if seasonal_val is not None:
                prediction = seasonal_val
            else:
                # Fallback: median of last min(12, len(df)) rows
                n = min(12, len(df))
                prediction = float(df["admissions"].iloc[-n:].median())

    # Clip to nonnegative
    prediction = max(0.0, float(prediction))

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
