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

sample_id: n093. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n045-d001", "hypothesis": "Averaging all prior-year observations within ±7 days of the target date (instead of using only the single closest observation) provides a more stable seasonal anchor by smoothing week-to-week noise in the prior season. Expected effect: reduces variance in long-lag forecasts, particularly when the single closest point is an outlier relative to its neighbors. Should improve or maintain long-lag MAE across the 7 gap origins.", "implementation_instructions": "Modify only the py_target_value computation in the long-lag branch (lag_days > 28): 1) prior_target_date = target_end_date - 364 days. 2) Find all rows where |date - prior_target_date| <= 7 days. 3) If count >= 1: py_target_value = mean of their admissions. 4) If count == 0: expand to |date - prior_target_date| <= 21 days and use the single closest (existing fallback). 5) If still none or nonfinite or <= 0: use overall median fallback (unchanged). Keep steps 4-9 of the parent (current_ref, prior_ref_value, guard at 30, ratio scaling with clip [0.75,1.25]) unchanged. Required inputs: history.csv, task.json. Fallback: if no observations within 21 days of prior_target_date, use overall median of all admissions, else last observation, else 0.0.", "rationale": "The parent selects a single observation closest to prior_target_date. In the long_lag control case, 2023-11-18=360 is used directly. The short_lag calendar_rows show 2023-11-11=231 and 2023-11-25=459 bracketing that period, indicating significant week-to-week variation in the prior season. A 3-week window average would be more robust to single-week anomalies.", "title": "Long-lag multi-week prior-year anchor average", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27", "2023-04-29"], "expected": "The low-base guard triggers (prior_ref_value=26 < 30), so prediction equals the window-average py_target_value (mean of prior-year obs within ±7d of 2023-11-18), which is >= 360 if 2023-11-11 is also in this case's history, or exactly 360 if it is the only obs in the window. In all cases prediction is finite and nonnegative."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 781.0071428571429. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Long-lag low-base guard for prior-year anchor.

Mechanism:
- If lag_days <= 28 (short-lag):
  Use the mean of the last min(4, n) observations, with fallback to last obs then 0.

- If lag_days > 28 (long-lag / seasonal gap):
  1. prior_target_date = target_end_date - 364 days.
  2. Find closest history date within 21 days -> py_target_value.
  3. If py_target_value is missing, nonfinite, or <= 0, fallback to overall
     finite positive median, else last finite nonnegative value, else 0.
  4. current_ref = median of last min(4, n) observations.
  5. prior_ref_date = last_obs_date - 364 days.
  6. Find closest history date within 7 days of prior_ref_date -> prior_ref_value.
  7. If prior_ref_value is missing, nonfinite, <= 0, or < 30,
     or if current_ref is nonfinite or <= 0: prediction = py_target_value.
  8. Otherwise: raw = current_ref / prior_ref_value,
     adj = 1 + 0.25 * (raw - 1), clip adj to [0.75, 1.25],
     prediction = py_target_value * adj.
  9. Clamp to finite nonnegative.

Key difference from parent: The parent used a union window (all obs within 21 days of
each current_window_date - 364d) requiring >= 4 observations. This version uses a single
prior_ref_date (last_obs_date - 364d) with a 7-day search window, and adds a low-base guard:
if prior_ref_value < 30, scaling is suppressed entirely. This avoids unstable ratios when
the prior-year reference is near zero (e.g., 26 in the control case).

Control trace (target_end_date=2024-11-16, last_obs=2024-04-27, lag_days=203):
- prior_target_date = 2023-11-18, closest obs = 360 -> py_target_value = 360
- current_ref = median([150, 178, 154, 151]) = 152.5
- prior_ref_date = 2023-04-29, closest obs = 26 -> prior_ref_value = 26
- prior_ref_value = 26 < 30 -> guard triggers, prediction = 360.0
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28:
            # Short-lag: mean of last min(4, n) observations
            k = min(4, n)
            prediction = float(df["admissions"].iloc[-k:].mean())
            if not np.isfinite(prediction) or prediction < 0:
                prediction = float(df["admissions"].iloc[-1])
                if not np.isfinite(prediction) or prediction < 0:
                    prediction = 0.0
        else:
            # Long-lag branch: prior-year anchor with low-base guard
            # Step 1-2: Find py_target_value
            prior_target_date = target_end_date - timedelta(days=364)
            target_ts = pd.Timestamp(prior_target_date)
            date_diffs = (df["date"] - target_ts).abs()
            idx = date_diffs.idxmin()
            min_diff_days = int(date_diffs.loc[idx].days)

            if min_diff_days <= 21:
                py_target_value = float(df["admissions"].iloc[idx])
            else:
                py_target_value = None

            # Step 3: Fallback if py_target_value is missing/nonfinite/<=0
            if (
                py_target_value is None
                or not np.isfinite(py_target_value)
                or py_target_value <= 0
            ):
                overall_median = float(df["admissions"].median())
                if np.isfinite(overall_median) and overall_median > 0:
                    prediction = overall_median
                else:
                    last_val = float(df["admissions"].iloc[-1])
                    if np.isfinite(last_val) and last_val >= 0:
                        prediction = last_val
                    else:
                        prediction = 0.0
            else:
                # Step 4: current_ref = median of last min(4, n) observations
                k = min(4, n)
                current_ref = float(np.median(df["admissions"].iloc[-k:]))

                # Step 5-6: prior_ref_date = last_obs_date - 364d, find closest within 7 days
                prior_ref_date = last_obs_date - timedelta(days=364)
                prior_ref_ts = pd.Timestamp(prior_ref_date)
                date_diffs2 = (df["date"] - prior_ref_ts).abs()
                idx2 = date_diffs2.idxmin()
                min_diff_days2 = int(date_diffs2.loc[idx2].days)

                if min_diff_days2 <= 7:
                    prior_ref_value = float(df["admissions"].iloc[idx2])
                else:
                    prior_ref_value = None

                # Step 7: Guard conditions
                if (
                    prior_ref_value is None
                    or not np.isfinite(prior_ref_value)
                    or prior_ref_value <= 0
                    or prior_ref_value < 30
                    or not np.isfinite(current_ref)
                    or current_ref <= 0
                ):
                    prediction = py_target_value
                else:
                    # Step 8: Compute ratio and adjustment
                    raw = current_ref / prior_ref_value
                    adj = 1.0 + 0.25 * (raw - 1.0)
                    adj = max(0.75, min(1.25, adj))
                    prediction = py_target_value * adj

                # Step 9: Clamp to finite nonnegative
                if not np.isfinite(prediction) or prediction < 0:
                    prediction = 0.0
                prediction = max(0.0, float(prediction))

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
