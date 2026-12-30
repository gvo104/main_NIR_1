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

sample_id: n060. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n029-d000", "hypothesis": "Averaging the seasonal ratio over 3 consecutive weeks reduces the variance of the intensity estimate, lowering MAE during peak season when week-to-week noise is high relative to the underlying trend. Expected benefit: 5-15% MAE reduction on short-lag origins where individual weeks are noisy.", "implementation_instructions": "For short-lag origins (last obs within 28 days of target_end_date): (1) Take the last 3 observations from history. (2) For each, compute ref_date = obs_date - 364 days and find the closest history row within 7 days. (3) If all 3 matches found and all matched admissions > 0: ratio = mean(3 obs values) / mean(3 matched last-year values). (4) Find same-week-last-year for target_end_date (within 7 days). (5) Forecast = max(0, ratio * target_ly_value). Fallback: if fewer than 3 matches found, use the available matches (minimum 1). If 0 matches or any denominator <= 0, fall back to last observation. For long-lag origins: unchanged from parent (same-week-last-year of target, fallback to last obs). Required inputs: history.csv, task.json. No external data needed.", "rationale": "The short_lag recent rows show high week-to-week variability (63, 95, 182) in the last three weeks. The parent's single-observation ratio (182/427) is sensitive to one week's deviation from the seasonal norm, whereas a 3-week mean ratio would be more stable.", "title": "Smoothed seasonal ratio (3-week mean)", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"], "expected": "Uses 3-week mean ratio: forecast = mean(63,95,182)/mean(ly_1026, ly_1102, 427) * 534. This differs from parent's single-obs ratio (182/427*534≈228) because the numerator is the 3-week mean (113.3) rather than just 182."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 339.1847403474301. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal ratio method for short-lag origins in Texas influenza hospital admissions.

Mechanism:
- If the last published observation is within 28 days of target_end_date (short-lag
  origins), we use a seasonal ratio forecast:
  1. Compute ref_date = last_obs_date - 364 days (same week last year as the last observation).
  2. Find the history row closest to ref_date; if within 7 days and its admissions > 0,
     compute ratio = last_obs_admissions / that_admissions.
  3. Compute seasonal_target = target_end_date - 364 days (same week last year as the target).
  4. Find the history row closest to seasonal_target; if within 7 days,
     prediction = max(0, ratio * that_admissions).
  Fallbacks: if either seasonal row is not found within 7 days, or the denominator
  is <= 0, use prediction = max(0, last_obs_admissions).

- If the last published observation is more than 28 days before target_end_date
  (long-lag origins), use the same-week-last-year observation (target_end_date
  minus 364 days) as the forecast. Fallback: if no seasonal match within 7 days,
  use the last observation.

- If history is empty, predict 0.0.

This method captures the current flu season's relative intensity via the ratio of
the latest observation to its same-week-last-year counterpart, then projects that
intensity onto last year's target-week value. It adapts to both seasonal timing
and interannual variation, which pure persistence or trend extrapolation cannot.
"""

import json
import os
from datetime import timedelta

import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Safety: keep only observations published on or before issue_date
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    # If no rows, prediction = 0.0
    if len(df) == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        last_obs_admissions = float(df["admissions"].iloc[-1])

        # Compute lag in days
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28:
            # Short-lag: seasonal ratio method
            # Step 1: Find same-week-last-year as the last observation
            ref_date = last_obs_date - timedelta(days=364)
            date_diffs_ref = (df["date"] - ref_date).abs()
            ref_pos = int(np.argmin(date_diffs_ref.values))
            ref_diff_days = date_diffs_ref.iloc[ref_pos].days

            # Step 2: Find same-week-last-year as the target
            seasonal_target = target_end_date - timedelta(days=364)
            date_diffs_target = (df["date"] - seasonal_target).abs()
            target_pos = int(np.argmin(date_diffs_target.values))
            target_diff_days = date_diffs_target.iloc[target_pos].days

            # Check conditions for the ratio method
            if (
                ref_diff_days <= 7
                and date_diffs_target.iloc[target_pos].days <= 7
                and float(df["admissions"].iloc[ref_pos]) > 0
            ):
                ref_admissions = float(df["admissions"].iloc[ref_pos])
                target_admissions = float(df["admissions"].iloc[target_pos])
                ratio = last_obs_admissions / ref_admissions
                prediction = max(0.0, ratio * target_admissions)
            else:
                # Fallback: use last observation
                prediction = max(0.0, last_obs_admissions)
        else:
            # Long-lag: use same-week-last-year (364 days before target)
            seasonal_target = target_end_date - timedelta(days=364)
            date_diffs = (df["date"] - seasonal_target).abs()
            min_pos = int(np.argmin(date_diffs.values))
            min_diff_days = date_diffs.iloc[min_pos].days

            if min_diff_days <= 7:
                seasonal_admissions = float(df["admissions"].iloc[min_pos])
                prediction = max(0.0, seasonal_admissions)
            else:
                # Fallback: no seasonal match within 7 days, use last observation
                prediction = max(0.0, last_obs_admissions)

    # Ensure finite nonnegative
    if not np.isfinite(prediction) or prediction < 0:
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
