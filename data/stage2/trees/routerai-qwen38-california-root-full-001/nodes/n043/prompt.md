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

sample_id: n043. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n020-d001", "hypothesis": "A single prior-year observation is a noisy estimate of the seasonal level at the target week. Replacing it with the median of all prior-year observations within ±21 days of the prior target date reduces variance in the seasonal anchor, improving long-lag MAE. Expected benefit is on the 7 long-lag origins where a single prior-year week may be an outlier within the seasonal window.", "implementation_instructions": "Read task.json and history.csv as in the parent. Compute lag_days. If lag_days > 28 (long-lag branch): prior_target_date = target_end_date - 364d. Define window [prior_target_date - 21d, prior_target_date + 21d]. Select all history observations with dates in this window. If count >= 2: py_anchor = median of those observations. If count == 1: py_anchor = that single value. If count == 0: fallback to current_median (median of all history admissions). Then compute the ±182d window around prior_target_date as in the parent for py_median. If py_anchor > 0 and py_median > 0 and window_len >= 4: prediction = py_anchor * (current_median / py_median). Else: prediction = py_anchor. Fallback if py_anchor is 0 or unavailable: prediction = current_median. If lag_days <= 28: retain parent's pure persistence (last observation value). Clamp to [0, inf], ensure finite. Write to ./working/prediction.json.", "rationale": "The parent's long-lag branch selects the single closest prior-year observation and scales it by a median ratio. In the long_lag fixed case, the prior target is 2023-11-16 and the closest observation is 2023-11-18 (360 admissions). The history spans 2022-10-01 to 2024-04-27, so roughly 8 weekly observations fall within ±21 days of 2023-11-16. Using their median as the seasonal anchor is more robust to a single anomalous week while preserving the same level-scaling mechanism.", "title": "Long-lag multi-week seasonal median", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27", "2024-04-20"], "expected": "Long-lag branch taken (lag_days=203>28). prior_target_date=2023-11-16. The ±21d window [2023-10-26, 2023-12-07] contains multiple weekly observations including 2023-11-18 (360). py_anchor = median of all obs in that window (>=2 obs), which differs from the parent's single-value 360. Prediction = py_anchor * (current_median/py_median), a finite nonnegative value."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 517.2800143563595. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Short-lag latest-week persistence for one-week-ahead forecasting of weekly CA flu admissions.

Mechanism:
- If lag_days <= 28 (short-lag / recent data):
  Use the admissions value of the last observation (persistence).
  The hypothesis is that when data is recent, the most recent week is the best
  predictor of the next week, especially when the recent path is turning.
  This replaces the parent's mean of last 4 observations.

- If lag_days > 28 (long-lag / seasonal gap):
  Retain the parent's level-adjusted seasonal index:
  1. Compute prior_target_date = target_end_date - 364 days.
  2. Find the observation closest to prior_target_date; if within 21 days, use it as py_target_val.
  3. Define a prior-year window: all observations within [prior_target_date - 182d, prior_target_date + 182d].
  4. Compute py_median = median of observations in that window.
  5. Compute current_median = median of all observations in history.
  6. If py_target_val > 0, py_median > 0, and window has >= 4 observations:
       prediction = py_target_val * (current_median / py_median)
  7. Fallback: py_target_val if available, else current_median, else 0.

Applicability:
- Short-lag: The last published week is closest to target_end_date and should dominate.
- Long-lag: Last observation is stale; prior-year same-week provides seasonal anchor.

Control check trace (target_end_date=2024-11-23, last_obs=2024-11-09, lag_days=14):
- lag_days=14 <= 28, so short-lag branch is taken.
- Last observation value = 142.
- prediction = 142.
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
        # --- Long-lag branch: level-adjusted seasonal index ---
        prior_target_date = target_end_date - timedelta(days=364)

        # Find observation closest to prior_target_date
        target_ts = pd.Timestamp(prior_target_date)
        date_diffs = (df["date"] - target_ts).abs()
        idx = date_diffs.idxmin()
        min_diff_days = int(date_diffs.loc[idx].days)

        if min_diff_days <= 21:
            py_target_val = float(df["admissions"].iloc[idx])

            # Prior-year window: ±182 days around prior_target_date
            window_start = pd.Timestamp(prior_target_date - timedelta(days=182))
            window_end = pd.Timestamp(prior_target_date + timedelta(days=182))

            window_mask = (df["date"] >= window_start) & (df["date"] <= window_end)
            window_obs = df.loc[window_mask, "admissions"]
            window_len = len(window_obs)

            if window_len >= 4:
                py_median = float(window_obs.median())

                if py_target_val > 0 and py_median > 0:
                    level_ratio = current_median / py_median
                    prediction = py_target_val * level_ratio
                else:
                    prediction = py_target_val
            else:
                prediction = py_target_val
        else:
            # No observation close enough to prior-year target
            prediction = current_median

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
