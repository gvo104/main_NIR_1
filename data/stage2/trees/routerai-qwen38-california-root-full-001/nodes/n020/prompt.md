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

sample_id: n020. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n009-d000", "hypothesis": "For the 28 origins with target_lag_days=14, the last published week is closest to target_end_date and should dominate a one-week-ahead point forecast. Replacing the parent's mean of the last four weeks with the last observation should reduce MAE when the recent path is turning, such as short_lag where 2024-11-09=142 follows 2024-10-19=70 and 2024-10-26=130.", "implementation_instructions": "Modify the parent program only in the branch where lag_days=(target_end_date-last_obs_date).days is <=28. Read ./input/task.json and ./input/history.csv, sort by date, and compute lag_days. If history is empty, write prediction 0. If lag_days<=28 and n>=1, set prediction to the admissions value of the last row (2024-11-09 in the check case); if that value is not finite/nonnegative, set prediction to 0. If lag_days>28, retain the parent long-lag branch, including its closest prior-year anchor and zero-denominator fallbacks, or if implementing standalone use the closest prior-year observation within 21 days, else overall median, else 0. Clamp the final value to finite nonnegative.", "rationale": "n000 persistence baseline has lower MAE (525.77) than n003 (541.11) and n009 (782.26), and short-lag origins are 28/35, so the parent's 4-week mean in the short-lag branch is a plausible source of excess error; the fixed short_lag case shows a volatile recent sequence 70,130,89,142.", "title": "Short-lag latest-week persistence", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-10-26", "2024-10-19"], "expected": "Because target_lag_days=14 triggers the short-lag branch and the last released row is 2024-11-09 with admissions=142, the prediction is exactly 142."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 782.2585857849309. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Level-adjusted seasonal index for one-week-ahead forecasting of weekly CA flu admissions.

Mechanism:
- If lag_days > 28 (long-lag / seasonal gap):
  1. Compute prior_target_date = target_end_date - 364 days (preserves day-of-week).
  2. Find the observation closest to prior_target_date; if within 21 days, use it as py_target_val.
  3. Define a prior-year window: all observations within [prior_target_date - 182d, prior_target_date + 182d].
  4. Compute py_median = median of observations in that window.
  5. Compute current_median = median of all observations in history.
  6. If py_target_val > 0, py_median > 0, and window has >= 4 observations:
       prediction = py_target_val * (current_median / py_median)
     This level-ratio corrects for interannual intensity shifts.
  7. Fallback: py_target_val if available, else current_median.

- If lag_days <= 28 (short-lag):
  Use the mean of the last min(4, n) observations as a simple recent-level baseline.

Applicability:
- Long-lag: Last observation is stale (e.g., spring data when target is in peak flu season).
  The prior-year same-week provides the correct seasonal anchor; the level ratio adjusts
  for overall intensity differences between the current and prior seasons.
- Short-lag: Data is recent enough that a simple level estimate suffices.

Control check trace (target_end_date=2024-11-16, last_obs=2024-04-27, lag_days=203):
- prior_target_date = 2023-11-18, closest obs value = 360
- Prior-year window [2023-05-19, 2024-05-19] contains ~52 observations from history
- level_ratio = current_median / py_median (expected in [0.5, 2.0])
- prediction = 360 * level_ratio, expected in [180, 720]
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
    last_obs_date = df["date"].iloc[-1]
    lag_days = (target_end_date - last_obs_date).days

    # Overall median (ultimate fallback)
    current_median = float(df["admissions"].median())

    if lag_days > 28:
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

    else:
        # --- Short-lag branch: mean of last 4 observations ---
        k = min(4, n)
        prediction = float(df["admissions"].iloc[-k:].mean())

    # Clamp to nonnegative and ensure finite
    if not np.isfinite(prediction) or prediction < 0:
        prediction = current_median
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
