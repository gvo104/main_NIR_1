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

sample_id: n045. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n021-d001", "hypothesis": "The seven gap origins with 160-203 day lead times need a stable seasonal anchor. The parent's ratio scaling can be unstable when the prior-year contemporaneous base is near zero. Suppressing the scale when that prior-year reference is below 30 preserves the prior-year target and should reduce inflated long-lag errors.", "implementation_instructions": "Modify only the parent's lag_days > 28 branch. Read task.json and history.csv, sort by date, and compute lag_days = target_end_date - last_obs_date. If n == 0, output 0. Compute prior_target_date = target_end_date - timedelta(days=364) and take the closest history observation within 21 days as py_target_value. If py_target_value is missing, nonfinite, or <= 0, fallback to the overall finite positive median, else the last finite nonnegative value, else 0. Otherwise compute current_ref as the median of the last up to 4 observations. Compute prior_ref_date = last_obs_date - timedelta(days=364) and take the closest history observation within 7 days as prior_ref_value. If prior_ref_value is missing, nonfinite, <= 0, or < 30, or if current_ref is nonfinite or <= 0, prediction = py_target_value. Otherwise raw = current_ref / prior_ref_value, adj = 1 + 0.25 * (raw - 1), clip adj to [0.75, 1.25], and prediction = py_target_value * adj. Clamp prediction to a finite nonnegative number. Leave the parent short-lag branch unchanged. Scaling is performed only when prior_ref_value >= 30, so zero denominators are avoided.", "rationale": "long_lag rows show 2024-04-27=151 next to prior-year 2023-04-29=26, while the prior-year target 2023-11-18=360; a ratio based on 26 is a low, noisy denominator.", "title": "Long-lag low-base guard for prior-year anchor", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-04-29", "2023-11-18"], "expected": "Branch lag_days > 28 is taken; py_target 2023-11-18=360 and prior_ref 2023-04-29=26 is below 30, so the low-base guard suppresses scaling and prediction is 360.0."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 784.85. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Conservative contemporaneous seasonal index for one-week-ahead forecasting of weekly CA flu admissions.

Mechanism:
- If lag_days <= 28 (short-lag):
  Use the mean of the last min(4, n) observations, with fallback to last obs then 0.

- If lag_days > 28 (long-lag / seasonal gap):
  1. prior_target_date = target_end_date - 364 days (preserves day-of-week).
  2. Find the closest history date within 21 days -> py_target_val.
  3. If none or py_target_val <= 0, fallback to overall median (if finite positive),
     else last obs (if finite nonnegative), else 0.
  4. Form current_window = last min(4, n) observations.
  5. Form prior_window = all observations within 21 days of each (current_window_date - 364d).
  6. If len(current_window) >= 4, len(prior_window) >= 4,
     median(prior_window) > 0, and median(current_window) > 0:
         raw = median(current_window) / median(prior_window)
         adj = 1 + 0.25 * (raw - 1)
         adj = clip(adj, 0.75, 1.25)
         prediction = py_target_val * adj
  7. If any prerequisite fails, prediction = py_target_val.
  8. Clamp to finite nonnegative.

Key difference from parent: Instead of using a +/-182-day window around prior_target_date and the
overall history median (which mixes unrelated seasons and can produce unstable long-lag forecasts),
this uses the contemporaneous ratio between the current recent weeks and their prior-year same-calendar
counterparts. The 0.25 shrinkage factor and [0.75, 1.25] clip make the adjustment conservative,
preserving the seasonal anchor while incorporating current-season level information.

Control trace (target_end_date=2024-11-16, last_obs=2024-04-27, lag_days=203):
- prior_target_date = 2023-11-18, closest obs = 360 -> py_target_val = 360
- current_window = last 4: [150, 178, 154, 151], median = 152.5
- prior_window dates: 2023-04-07, 2023-04-14, 2023-04-21, 2023-04-28 (each +/- 21d)
  Union covers ~2023-03-17 to 2023-05-19, contains >= 4 observations (e.g., 2023-04-29=26)
- prior_median > 0, cur_median > 0 -> raw = 152.5 / prior_median
- adj = 1 + 0.25*(raw-1), clipped to [0.75, 1.25]
- prediction = 360 * adj, in [270, 450]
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
            # Long-lag branch: conservative contemporaneous seasonal index
            prior_target_date = target_end_date - timedelta(days=364)
            target_ts = pd.Timestamp(prior_target_date)
            date_diffs = (df["date"] - target_ts).abs()
            idx = date_diffs.idxmin()
            min_diff_days = int(date_diffs.loc[idx].days)

            if min_diff_days <= 21:
                py_target_val = float(df["admissions"].iloc[idx])
            else:
                py_target_val = None

            if py_target_val is None or py_target_val <= 0:
                # Fallback chain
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
                # Form current_window: last min(4, n) observations
                k = min(4, n)
                current_window = df.iloc[-k:]
                current_dates = current_window["date"].values
                current_vals = current_window["admissions"].values

                # Form prior_window: all observations within 21 days of each
                # (current_window_date - 364d)
                prior_mask = pd.Series(False, index=df.index)
                for cd in current_dates:
                    cd_ts = pd.Timestamp(cd)
                    prior_date = cd_ts - pd.Timedelta(days=364)
                    lo = prior_date - pd.Timedelta(days=21)
                    hi = prior_date + pd.Timedelta(days=21)
                    mask = (df["date"] >= lo) & (df["date"] <= hi)
                    prior_mask = prior_mask | mask

                prior_window = df.loc[prior_mask, "admissions"]

                cur_median = float(np.median(current_vals))
                prior_median = (
                    float(prior_window.median()) if len(prior_window) > 0 else 0.0
                )

                if (
                    len(current_window) >= 4
                    and len(prior_window) >= 4
                    and prior_median > 0
                    and cur_median > 0
                ):
                    raw = cur_median / prior_median
                    adj = 1.0 + 0.25 * (raw - 1.0)
                    adj = max(0.75, min(1.25, adj))
                    prediction = py_target_val * adj
                else:
                    prediction = py_target_val

            # Clamp to finite nonnegative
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
