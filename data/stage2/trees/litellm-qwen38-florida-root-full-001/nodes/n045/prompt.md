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

sample_id: n045. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n021-d001", "hypothesis": "Blending the seasonal anchor with the last observation at 70/30 provides a more robust long-lag forecast when the two diverge substantially. The seasonal anchor captures the expected seasonal level, while the last observation anchors the prediction to the current season's observed intensity, reducing the risk of large errors in either mild or severe seasons.", "implementation_instructions": "1. Read history.csv and task.json as in the parent. 2. Compute lag_days = (target_end_date - last_date).days. 3. If lag_days <= 28: prediction = last_val (unchanged). 4. If lag_days > 28: find the row closest to (target_end_date - 364d) within 35 days (ties broken by earliest date). If found, T = that row's admissions; else T = last_val. 5. prediction = 0.7 * T + 0.3 * last_val. 6. Clamp to nonnegative finite. Fallback: if no seasonal row found, T = last_val, so prediction = last_val (reduces to persistence).", "rationale": "In the long_lag fixed input, T=652 (2023-11-18) and last_val=266 (2024-04-27) diverge by a factor of 2.5. A pure seasonal anchor (652) assumes the 2024-25 season matches 2023-24 intensity, while persistence (266) ignores the strong seasonal signal entirely. A 70/30 blend (520.4) hedges between the two extremes and should perform well across varying season intensities.", "title": "Damped seasonal blend for long lags", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18"], "expected": "Long-lag branch taken (lag=203>28); T=652 from 2023-11-18, last_val=266; prediction = 0.7*652 + 0.3*266 = 520.4"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 429.4428571428571. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Shrunk additive offset for long lags - weekly Florida influenza hospital admissions.

Mechanism:
  1. Read and sort history.csv by date.
  2. Read target_end_date from task.json.
  3. Compute lag_days = (target_end_date - last_date).days.
  4. If lag_days <= 28: prediction = last_val (latest observation).
  5. Otherwise (long lag):
     a. Find seasonal anchor T: closest row to (target_end_date - 364d) within 35 days,
        breaking ties by earliest date. If none found, T = last_val.
     b. Find offset counterpart: closest row to (last_date - 364d) within 35 days,
        breaking ties by earliest date. If found, D = last_val - counterpart_val; else D = 0.
     c. Shrink D: D = 0.5 * D, capped to +/- 0.75 * max(T, last_val, 1.0).
     d. prediction = T + D.
  6. If prediction is not finite or negative, set to 0.

This avoids over-scaling by using an additive (shrunk) offset rather than a
multiplicative ratio. The seasonal anchor T captures the previous-year level at
the target time, and the halved offset D captures the current-season deviation
from the previous year more conservatively.

Control trace (issue_date=2024-11-06, target_end_date=2024-11-16):
  - last_date = 2024-04-27, last_val = 266
  - lag_days = 203 > 28 -> long lag branch
  - seasonal_date = 2024-11-16 - 364d = 2023-11-18 -> T = 652
  - offset_date = 2024-04-27 - 364d = 2023-04-29 -> counterpart = 137
  - D = 266 - 137 = 129, halved = 64.5, cap = 0.75*652 = 489 -> D = 64.5
  - prediction = 652 + 64.5 = 716.5
"""

import json
import os
import pandas as pd
import numpy as np


def find_closest_row(df, target_date, max_days=35):
    """Find the row in df closest to target_date within max_days.
    Ties broken by earliest date (idxmin returns first minimum in sorted frame).
    Returns (date, admissions) or None if no row within max_days."""
    if len(df) == 0:
        return None
    date_diffs = (df["date"] - target_date).abs()
    idx = date_diffs.idxmin()
    min_gap = date_diffs.min()
    if min_gap <= pd.Timedelta(days=max_days):
        return df.loc[idx, "date"], float(df.loc[idx, "admissions"])
    return None


def main():
    # Read inputs
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open("./input/task.json") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0}, f)
        return

    last_date = df.iloc[-1]["date"]
    last_val = float(df.iloc[-1]["admissions"])

    lag_days = (target_end_date - last_date).days

    if lag_days <= 28:
        prediction = last_val
    else:
        # Step 6: Find seasonal anchor T
        seasonal_date = target_end_date - pd.Timedelta(days=364)
        seasonal_result = find_closest_row(df, seasonal_date, max_days=35)
        if seasonal_result is not None:
            T = seasonal_result[1]
        else:
            T = last_val

        # Step 7: Find offset counterpart
        offset_date = last_date - pd.Timedelta(days=364)
        offset_result = find_closest_row(df, offset_date, max_days=35)
        if offset_result is not None:
            D = last_val - offset_result[1]
        else:
            D = 0.0

        # Step 8: Shrink and cap D
        D = 0.5 * D
        cap = 0.75 * max(T, last_val, 1.0)
        D = max(-cap, min(cap, D))

        # Step 9: prediction
        prediction = T + D

    # Step 10: Ensure finite and nonnegative
    prediction = float(prediction)
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Step 11: Write output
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
