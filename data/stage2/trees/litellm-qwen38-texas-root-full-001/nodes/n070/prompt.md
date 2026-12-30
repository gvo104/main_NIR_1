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

sample_id: n070. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n034-d000", "hypothesis": "The parent's execution error stems from using a filtered boolean Series (date_diff[mask] == min_diff) as an indexer on df, whose index no longer matches. Combining the tolerance mask and min-diff condition into a single aligned boolean mask before indexing df fixes the bug while preserving the intended seasonal-ratio method. Expected effect: all 35 origins produce valid predictions, recovering the parent's intended MAE near the n016 baseline (~470).", "implementation_instructions": "1. Read ./input/task.json for target_end_date and issue_date. Read ./input/history.csv, parse dates, sort by date, filter to rows <= issue_date.\n2. Define find_nearest_value(df, target_date, tolerance_days=14): compute date_diff = (df['date'] - pd.Timestamp(target_date)).dt.days.abs(); build mask = date_diff <= tolerance_days; if not mask.any() return None; min_diff = date_diff[mask].min(); build final_mask = mask & (date_diff == min_diff); return float(df[final_mask].sort_values('date').iloc[0]['admissions']).\n3. In main: d0 = target_end_date - timedelta(days=364); b = find_nearest_value(df, d0, 14). d_last = df.iloc[-1]['date']; x_last = float(df.iloc[-1]['admissions']); d_a = d_last - timedelta(days=364); a = find_nearest_value(df, d_a, 14).\n4. If a is not None and a > 0 and b is not None: ratio = x_last/a; ratio = max(0.25, min(4.0, ratio)); prediction = max(0.0, b * ratio). Elif b is not None: prediction = b. Else: prediction = float(df['admissions'].tail(min(4, len(df))).mean()).\n5. Fallback if df empty: prediction = 0.0. Ensure finite and nonnegative. Write to ./working/prediction.json.", "rationale": "The traceback shows pandas.errors.IndexingError at line 46: date_diff[mask] has a filtered index that cannot be used to index df directly. The parent n016 (same 52-week analogue logic without ratio scaling) achieved MAE 470.77, confirming the core method is sound; only the ratio-scaling extension introduced the bug.", "title": "Fix find_nearest_value with aligned boolean mask", "check": {"case_id": "short_lag", "observation_dates": ["2023-11-25", "2023-11-11", "2024-11-09"], "expected": "b=534 (at 2023-11-25), a=427 (at 2023-11-11), x_last=182; ratio=182/427≈0.426; prediction≈227.6"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}
```

# Selected parent failure

Failure category: execution.

- Traceback (most recent call last):
  File "/workspace/.stage0-1fdf48e091934a6bb8fbc7d7cb657a11.py", line 103, in <module>
    main()
  File "/workspace/.stage0-1fdf48e091934a6bb8fbc7d7cb657a11.py", line 75, in main
    b = find_nearest_value(df, d0, tolerance_days=14)
        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/workspace/.stage0-1fdf48e091934a6bb8fbc7d7cb657a11.py", line 46, in find_nearest_value
    closest = df.loc[date_diff[mask] == min_diff]
              ~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/lib/python3.12/site-packages/pandas/core/indexing.py", line 1153, in __getitem__
    return self._getitem_axis(maybe_callable, axis=axis)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/lib/python3.12/site-packages/pandas/core/indexing.py", line 1375, in _getitem_axis
    return self._getbool_axis(key, axis=axis)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/lib/python3.12/site-packages/pandas/core/indexing.py", line 1171, in _getbool_axis
    key = check_bool_indexer(labels, key)
          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/lib/python3.12/site-packages/pandas/core/indexing.py", line 2575, in check_bool_indexer
    raise IndexingError(
pandas.errors.IndexingError: Unalignable boolean Series provided as indexer (index of the boolean Series and of the indexed object do not match).

Container exited with status 1.
- Traceback (most recent call last):
  File "/workspace/.stage0-a33fb31dfebc40539f48e78ed8edd1cb.py", line 103, in <module>
    main()
  File "/workspace/.stage0-a33fb31dfebc40539f48e78ed8edd1cb.py", line 75, in main
    b = find_nearest_value(df, d0, tolerance_days=14)
        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/workspace/.stage0-a33fb31dfebc40539f48e78ed8edd1cb.py", line 46, in find_nearest_value
    closest = df.loc[date_diff[mask] == min_diff]
              ~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/lib/python3.12/site-packages/pandas/core/indexing.py", line 1153, in __getitem__
    return self._getitem_axis(maybe_callable, axis=axis)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/lib/python3.12/site-packages/pandas/core/indexing.py", line 1375, in _getitem_axis
    return self._getbool_axis(key, axis=axis)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/lib/python3.12/site-packages/pandas/core/indexing.py", line 1171, in _getbool_axis
    key = check_bool_indexer(labels, key)
          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/lib/python3.12/site-packages/pandas/core/indexing.py", line 2575, in check_bool_indexer
    raise IndexingError(
pandas.errors.IndexingError: Unalignable boolean Series provided as indexer (index of the boolean Series and of the indexed object do not match).

Container exited with status 1.
- Traceback (most recent call last):
  File "/workspace/.stage0-f801e6e65e33455eb10408bbc2186905.py", line 103, in <module>
    main()
  File "/workspace/.stage0-f801e6e65e33455eb10408bbc2186905.py", line 75, in main
    b = find_nearest_value(df, d0, tolerance_days=14)
        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/workspace/.stage0-f801e6e65e33455eb10408bbc2186905.py", line 46, in find_nearest_value
    closest = df.loc[date_diff[mask] == min_diff]
              ~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/lib/python3.12/site-packages/pandas/core/indexing.py", line 1153, in __getitem__
    return self._getitem_axis(maybe_callable, axis=axis)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/lib/python3.12/site-packages/pandas/core/indexing.py", line 1375, in _getitem_axis
    return self._getbool_axis(key, axis=axis)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/lib/python3.12/site-packages/pandas/core/indexing.py", line 1171, in _getbool_axis
    key = check_bool_indexer(labels, key)
          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/lib/python3.12/site-packages/pandas/core/indexing.py", line 2575, in check_bool_indexer
    raise IndexingError(
pandas.errors.IndexingError: Unalignable boolean Series provided as indexer (index of the boolean Series and of the indexed object do not match).

Container exited with status 1.

Repair the selected parent while preserving the required interface.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Year-to-Year Seasonal Ratio Scaling for weekly Texas influenza hospital admissions.

Mechanism: Uses the 52-week seasonal analogue (b) scaled by the current/prior-year
ratio computed from the latest observation. Specifically:
- b = admissions value nearest to (target_end_date - 364 days) within 14 days
- a = admissions value nearest to (d_last - 364 days) within 14 days, where d_last
  is the most recent observation date
- ratio = x_last / a, bounded to [0.25, 4.0]
- prediction = max(0, b * ratio)

Fallbacks:
- If a is missing or zero: predict b (if available)
- If b is missing: predict mean of last 4 observations (or fewer)
- If history is empty: predict 0

Applicability: Best when the history contains both a prior-year target analogue
and a prior-year value near the latest observation. This imports the current
season's intensity relative to the prior year, improving forecasts when seasons
differ in level.

Material deviation: None. Implements the planner instructions exactly.
"""

import json
import math
import os
from datetime import datetime, timedelta

import pandas as pd


def find_nearest_value(df, target_date, tolerance_days=14):
    """Find the admissions value at target_date or nearest within tolerance_days.

    If tied, use the earliest date.
    Returns the float value if found, None otherwise.
    """
    date_diff = (df["date"] - pd.Timestamp(target_date)).dt.days.abs()
    mask = date_diff <= tolerance_days
    if not mask.any():
        return None

    min_diff = date_diff[mask].min()
    closest = df.loc[date_diff[mask] == min_diff]
    # If tied, use earliest date
    closest = closest.sort_values("date")
    return float(closest.iloc[0]["admissions"])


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
        d_last = df.iloc[-1]["date"]
        x_last = float(df.iloc[-1]["admissions"])

        # Compute b: nearest to target_end_date - 364 days
        d0 = target_end_date - timedelta(days=364)
        b = find_nearest_value(df, d0, tolerance_days=14)

        # Compute a: nearest to d_last - 364 days
        d_a = d_last - timedelta(days=364)
        a = find_nearest_value(df, d_a, tolerance_days=14)

        if a is not None and a > 0 and b is not None:
            ratio = x_last / a
            ratio = max(0.25, min(4.0, ratio))
            prediction = max(0.0, b * ratio)
        elif b is not None:
            prediction = b
        else:
            # Fallback: mean of last 4 observations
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
