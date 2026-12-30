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

sample_id: n008. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n003-d000", "hypothesis": "For short-lag origins (14-day gap), the last observation is highly predictive and the seasonal ratio adds noise (parent worse than baseline). For long-lag origins (161-203 day gap), the last observation is from a different season phase and the seasonal analogue is more reliable. A lag-dependent convex blend should outperform both the parent's uniform ratio and pure persistence.", "implementation_instructions": "Read history.csv and task.json. Compute last_obs (last row) and target_end_date. Find seasonal_analogue = row closest to (target_end_date - 364 days); if gap > 21 days, set seasonal_analogue = None. Compute lag_days = (target_end_date - last_obs_date).days. If lag_days <= 28: alpha = 0.8 (weight on persistence). Else: alpha = 0.2. If seasonal_analogue is None: forecast = last_obs_val. Else: forecast = alpha * last_obs_val + (1 - alpha) * seasonal_analogue_val. Ensure forecast is finite and nonnegative (clip to 0 if negative). Write to ./working/prediction.json. Fallback: if no row within 21 days of target-364d, use pure persistence. If history has fewer than 2 rows, use the single value.", "rationale": "The parent (MAE 437.50) underperforms the persistence baseline (MAE 407.74), indicating the ratio mechanism adds error. The 28 short-lag origins dominate the score, and for those the last observation is only 14 days before target—highly informative. The 7 long-lag origins have the last observation 161-203 days before target (e.g., April data for November), where persistence is poor and the seasonal analogue is the better signal.", "title": "Lag-aware blend of persistence and seasonal analogue", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25"], "expected": "forecast = 0.8*347 + 0.2*701 = 417.8; result should be between 347 and 701, closer to 347"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 437.5027941426551. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal Ratio (scaled annual analogue) for weekly Florida influenza hospital admissions.

Mechanism:
  1. Compute ratio = last_obs.admissions / last_year_same_period.admissions
     (last_year_same_period = row closest to last_obs.date - 364 days)
  2. Cap ratio to [0.3, 3.0]
  3. forecast = last_year_target.admissions * ratio
     (last_year_target = row closest to target_end_date - 364 days)

Fallback: if last_year_same or last_year_target is not found within 21 days,
use the pure annual analogue (last_year_target value, i.e. ratio=1).
If last_year_target itself is unavailable, fall back to the last observation.

Applicability: Both short-lag (14-day gap) and long-lag (up to 203-day gap)
origins. In long-lag, the ratio captures overall season intensity from the
most recent available peak/shoulder data.
"""

import json
import os
import pandas as pd
import numpy as np


def main():
    # Read inputs
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open("./input/task.json") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Step 2: last_obs = last row
    last_obs = df.iloc[-1]
    last_obs_date = last_obs["date"]
    last_obs_val = float(last_obs["admissions"])

    # Step 3: Find last_year_same = row closest to (last_obs.date - 364d)
    last_year_same_target = last_obs_date - pd.Timedelta(days=364)
    date_diffs_s = (df["date"] - last_year_same_target).abs()
    idx_s = date_diffs_s.idxmin()
    last_year_same_date = df.loc[idx_s, "date"]
    last_year_same_val = float(df.loc[idx_s, "admissions"])
    last_year_same_gap = int(date_diffs_s.min().days)

    # Step 6: Find last_year_target = row closest to (target_end_date - 364d)
    last_year_target_target = target_end_date - pd.Timedelta(days=364)
    date_diffs_t = (df["date"] - last_year_target_target).abs()
    idx_t = date_diffs_t.idxmin()
    last_year_target_date = df.loc[idx_t, "date"]
    last_year_target_val = float(df.loc[idx_t, "admissions"])
    last_year_target_gap = int(date_diffs_t.min().days)

    # Determine ratio with fallback logic
    if last_year_same_gap > 21 or last_year_target_gap > 21:
        # Fallback: pure annual analogue (ratio = 1)
        ratio = 1.0
    else:
        # Step 4: Compute ratio with zero guard
        if last_year_same_val == 0:
            ratio = 1.0
        else:
            ratio = last_obs_val / last_year_same_val

        # Step 5: Cap ratio to [0.3, 3.0]
        ratio = max(0.3, min(3.0, ratio))

    # Step 7: Compute forecast
    if last_year_target_gap > 21:
        # Extreme fallback: use last observation
        forecast = last_obs_val
    else:
        forecast = last_year_target_val * ratio

    # Ensure finite and nonnegative
    forecast = float(forecast)
    if not np.isfinite(forecast) or forecast < 0:
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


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
