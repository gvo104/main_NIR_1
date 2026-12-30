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

sample_id: n013. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n005-d001", "hypothesis": "During flu season onset (Oct-Nov), weekly admissions show strong upward trends. The parent uses the last observation which lags the trend. Adding half the 2-week change (last_obs + 0.5*(last_obs - obs_2_weeks_ago)) captures upward momentum and should reduce error on rising short-lag origins without hurting flat or declining ones (guarded by a positive-trend condition).", "implementation_instructions": "Read task.json and history.csv as in the parent. Filter to rows <= issue_date. If empty, prediction=0. Compute lag_days. If lag_days <= 28: if len(df) >= 3, compute trend = last_obs - df['admissions'].iloc[-3] (observation 2 weeks ago). If trend > 0: prediction = max(0, last_obs + 0.5 * trend). Else: prediction = max(0, last_obs). If len(df) < 3: prediction = max(0, last_obs). If lag_days > 28: use the parent's seasonal logic unchanged (closest row to target_end_date - 364, fallback to last_obs). Ensure finite nonnegative before writing.", "rationale": "In the short_lag case, the last six weekly values are 2, 79, 46, 63, 95, 182, showing a clear accelerating upward trend into the target week. The parent's pure persistence (182) likely under-predicts if the trend continues, while a trend-adjusted value (~225.5) better captures the momentum.", "title": "Trend-adjusted persistence for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-02", "2024-11-09"], "expected": "Trend = 182 - 95 = 87 > 0, so prediction = 182 + 0.5*87 = 225.5, which is strictly greater than the parent's value of 182."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 529.8. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal persistence for long-lag origins in Texas influenza hospital admissions.

Mechanism:
- If the last published observation is within 28 days of target_end_date (short-lag
  origins, 28 of 35), the last observation is the best predictor (short-run persistence).
- If the last published observation is more than 28 days before target_end_date
  (long-lag origins, 7 of 35 with 161-203 day gaps), the same-week-last-year
  observation (target_end_date minus 364 days) captures the seasonal level far
  better than a stale spring value. We look up the history row closest to
  target_end_date - 364 days (exact Saturday match expected) and use its admissions.
- Fallback: if no history row exists within 7 days of the seasonal target, use the
  last observation. If history is empty, use 0.0.

This improves over the parent (3-week average) on the 7 long-lag origins where the
parent uses a stale spring value (e.g., April ~150) to predict a November flu-season
target (e.g., ~373), systematically under-predicting.
"""

import json
import os
from datetime import timedelta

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
            # Short-lag: use last observation
            prediction = max(0.0, last_obs_admissions)
        else:
            # Long-lag: use same-week-last-year (364 days before target)
            seasonal_target = target_end_date - timedelta(days=364)

            # Find the row in history whose date is closest to seasonal_target
            date_diffs = (df["date"] - seasonal_target).abs()
            min_diff_idx = date_diffs.idxmin()
            min_diff_days = date_diffs.loc[min_diff_idx].days

            if min_diff_days <= 7:
                seasonal_admissions = float(df["admissions"].iloc[min_diff_idx])
                prediction = max(0.0, seasonal_admissions)
            else:
                # Fallback: no seasonal match within 7 days, use last observation
                prediction = max(0.0, last_obs_admissions)

    # Ensure finite nonnegative
    if not pd.notna(prediction) or prediction < 0:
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
