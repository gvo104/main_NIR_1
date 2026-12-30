# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Illinois influenza hospital admissions.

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
- 2022-10-01,10
- 2022-10-08,12
- 2022-10-15,28
- 2024-04-13,186
- 2024-04-20,122
- 2024-04-27,86

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n004. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n001-d000", "hypothesis": "The parent applies seasonal naive to all origins, but for 14-day lag origins the last observed value is a much better predictor than a year-ago value because the current level differs from last year's. Switching to persistence for short-lag origins (lag ≤ 28 days) and retaining seasonal naive for long-lag origins should recover the baseline's performance on the 28 short-lag origins while preserving the seasonal benefit on the 7 long-lag origins. Expected MAE improvement: significant reduction from 450.6 toward or below the 275.23 baseline.", "implementation_instructions": "1. Read task.json to get target_end_date and compute target_lag_days = (target_end_date - last_observation_date).days. 2. Read history.csv, sort by date. 3. If target_lag_days <= 28: prediction = last observed admissions value (persistence). 4. If target_lag_days > 28: apply the parent's seasonal naive logic — compute target_end_date - 365 days, find closest observation within ±14 days; if found use its value, else use mean of 3 nearest. 5. Fallback: if history has fewer than 53 rows and lag > 28, use median of observations in same calendar month ±1. If history is empty, prediction = 0. 6. Ensure prediction is finite and nonnegative. Write to ./working/prediction.json.", "rationale": "The baseline persistence method scores 275.23 while the seasonal naive parent scores 450.6. The 28 short-lag origins (14-day lag) dominate the score. In the short_lag fixed input, the last observation is 34 (2024-11-09) but the seasonal analogue (2023-11-25) is 102 — a 3x overestimate relative to the current level. The parent's uniform seasonal approach is clearly harmful for short-lag origins.", "title": "Lag-adaptive hybrid: persistence for short lag, seasonal naive for long lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "target_lag_days=14 ≤ 28, so persistence branch is taken; prediction equals 34 (the admissions value on 2024-11-09, the last row)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 450.6. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Annual Analogue (Seasonal Naive) forecast for weekly Illinois influenza hospital admissions.

Mechanism:
  - Compute target_end_date minus 365 days.
  - Find the observation in history closest to that date (within ±14 days).
  - Forecast = that observation's admissions value.
  - If no observation within ±14 days, use the mean of the 3 nearest observations.
  - Fallback (history < 53 rows): median of observations in the same calendar month ±1.

Applicability:
  - Primary model for long-lag origins (lag > 60 days) where no recent data exists.
  - Safe baseline for short-lag origins, leveraging stable annual periodicity.

Deviation note:
  - Uses 365-day offset as specified in the planner instructions. Since data is weekly
    (Saturdays), this may land 0-1 day off from the exact 52-week (364-day) analogue,
    but the ±14-day search window absorbs this.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    if n_rows < 53:
        # Fallback: median of observations in same calendar month ±1
        target_month = target_end_date.month
        months_in_range = {
            ((target_month - 1) % 12) + 1,
            target_month,
            ((target_month + 1) % 12) + 1,
        }
        mask = df["date"].dt.month.isin(months_in_range)
        if mask.sum() > 0:
            prediction = float(df.loc[mask, "admissions"].median())
        else:
            prediction = float(df["admissions"].median())
    else:
        # Main mechanism: annual analogue
        target_minus_1yr = target_end_date - pd.Timedelta(days=365)

        # Compute absolute date differences to the 1-year-prior target
        date_diffs = (df["date"] - target_minus_1yr).abs()
        closest_idx = date_diffs.idxmin()
        closest_diff = date_diffs[closest_idx]

        if closest_diff <= pd.Timedelta(days=14):
            # Within ±14 days: use that single observation
            prediction = float(df.loc[closest_idx, "admissions"])
        else:
            # No observation within ±14 days: mean of 3 nearest
            n_nearest = min(3, n_rows)
            nearest_indices = date_diffs.nsmallest(n_nearest).index
            prediction = float(df.loc[nearest_indices, "admissions"].mean())

    # Ensure finite and nonnegative
    if not np.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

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
