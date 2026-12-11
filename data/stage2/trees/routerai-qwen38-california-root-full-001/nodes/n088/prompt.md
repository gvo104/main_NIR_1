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

sample_id: n088. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n043-d000", "hypothesis": "Using observations from all available prior years (not just the most recent) in the ±21-day anchor window reduces variance in the seasonal estimate. For the 7 long-lag origins, a single prior-year peak can be atypically high or low; the median across 2+ years is more robust. Expected effect: modest MAE reduction on the 7 long-lag origins (161-203 day gaps), translating to a small overall improvement.", "implementation_instructions": "Modify the long-lag branch (lag_days > 28) as follows:\n1. For each year offset in [364, 728, 1092] days (i.e., 1, 2, 3 years prior):\n   a. Compute prior_date = target_end_date - timedelta(days=offset)\n   b. Define ±21-day window around prior_date\n   c. Collect all history observations with dates in this window\n   d. If count >= 1, record the median of those observations as that year's anchor\n2. Collect all available year-anchors into a list (typically 2 entries for 83+ row histories)\n3. py_anchor = median of the year-anchor list (if list non-empty); else fallback to current_median\n4. For level scaling, use the same ±182d window logic as the parent but applied to the most recent prior year only (to avoid mixing different seasonal intensities in the denominator)\n5. Apply level scaling: prediction = py_anchor * (current_median / py_median) if conditions met, else py_anchor\n6. Fallback: if no prior-year observations found in any window, use current_median\n\nRequired inputs: history.csv (date, admissions), task.json (target_end_date). No new external data needed.\n\nFallback for missing prerequisites: if the anchor list is empty (no prior-year observations in any ±21d window), set py_anchor = current_median. If py_median is 0 or window_len < 4, skip level scaling and use py_anchor directly. If prediction is not finite or negative, clamp to 0.", "rationale": "History spans from 2022-10-01 to 2024-04-27 (83 rows at the first origin), meaning for a November 2024 target, observations from both November 2023 and November 2022 are available. The parent uses only the most recent prior year's ±21d window median, discarding the second prior year's information entirely.", "title": "Long-lag multi-year seasonal anchor", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2023-04-29"], "expected": "Long-lag branch taken (lag=203>28). Year-1 anchor window [2023-10-28, 2023-12-09] contains 2023-11-18 (360) and neighbors. Year-2 anchor window [2022-10-22, 2022-12-03] contains observations from the 2022 season. py_anchor = median of both year-anchors, which differs from parent's single-year median. Prediction is finite and nonnegative."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 517.5374862780078. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Long-lag multi-week seasonal median for one-week-ahead forecasting of weekly CA flu admissions.

Mechanism:
- If lag_days <= 28 (short-lag / recent data):
  Use the admissions value of the last observation (persistence).

- If lag_days > 28 (long-lag / seasonal gap):
  1. Compute prior_target_date = target_end_date - 364 days.
  2. Define a ±21-day window around prior_target_date.
  3. Select all history observations with dates in this window.
     - If count >= 2: py_anchor = median of those observations.
     - If count == 1: py_anchor = that single value.
     - If count == 0: fallback to current_median (median of all history admissions).
  4. Define a ±182-day window around prior_target_date for level scaling.
  5. Compute py_median = median of observations in the ±182d window.
  6. Compute current_median = median of all observations in history.
  7. If py_anchor > 0 and py_median > 0 and window_len >= 4:
       prediction = py_anchor * (current_median / py_median)
     Else:
       prediction = py_anchor
  8. Fallback if py_anchor is 0 or unavailable: prediction = current_median.

Deviation from parent:
  The parent used a single closest prior-year observation as the seasonal anchor.
  This version replaces it with the median of all observations within ±21 days of
  the prior target date, reducing variance in the seasonal anchor on long-lag origins
  where a single prior-year week may be an outlier.

Control check trace (target_end_date=2024-11-16, last_obs=2024-04-27, lag_days=203):
  - lag_days=203 > 28, so long-lag branch is taken.
  - prior_target_date = 2024-11-16 - 364d = 2023-11-18.
  - ±21d window: [2023-10-28, 2023-12-09].
  - Multiple weekly observations fall in this window (including 2023-11-18 with 360).
  - py_anchor = median of those observations (differs from parent's single 360).
  - ±182d window for py_median is computed.
  - prediction = py_anchor * (current_median / py_median), a finite nonnegative value.
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    # If history is empty, write prediction 0
    if n == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    last_obs_date = df["date"].iloc[-1]
    lag_days = (target_end_date - last_obs_date).days

    # Overall median (ultimate fallback)
    current_median = float(df["admissions"].median())

    if lag_days <= 28:
        # --- Short-lag branch: latest-week persistence ---
        last_val = float(df["admissions"].iloc[-1])
        if not np.isfinite(last_val) or last_val < 0:
            prediction = 0.0
        else:
            prediction = last_val
    else:
        # --- Long-lag branch: multi-week seasonal median with level adjustment ---
        prior_target_date = target_end_date - timedelta(days=364)
        prior_target_ts = pd.Timestamp(prior_target_date)

        # Step 2-3: ±21-day window around prior_target_date for py_anchor
        anchor_window_start = prior_target_ts - pd.Timedelta(days=21)
        anchor_window_end = prior_target_ts + pd.Timedelta(days=21)

        anchor_mask = (df["date"] >= anchor_window_start) & (
            df["date"] <= anchor_window_end
        )
        anchor_obs = df.loc[anchor_mask, "admissions"]
        anchor_count = len(anchor_obs)

        if anchor_count >= 2:
            py_anchor = float(anchor_obs.median())
        elif anchor_count == 1:
            py_anchor = float(anchor_obs.iloc[0])
        else:
            # No observations in the ±21d window; fallback
            py_anchor = current_median

        # Step 4-5: ±182-day window around prior_target_date for py_median
        level_window_start = prior_target_ts - pd.Timedelta(days=182)
        level_window_end = prior_target_ts + pd.Timedelta(days=182)

        level_mask = (df["date"] >= level_window_start) & (
            df["date"] <= level_window_end
        )
        level_obs = df.loc[level_mask, "admissions"]
        window_len = len(level_obs)

        # Step 6-7: Apply level scaling if conditions are met
        if py_anchor > 0 and window_len >= 4:
            py_median = float(level_obs.median())
            if py_median > 0:
                level_ratio = current_median / py_median
                prediction = py_anchor * level_ratio
            else:
                prediction = py_anchor
        else:
            # Fallback if py_anchor is 0 or window too small
            prediction = py_anchor if py_anchor > 0 else current_median

    # Clamp to nonnegative and ensure finite
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0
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
