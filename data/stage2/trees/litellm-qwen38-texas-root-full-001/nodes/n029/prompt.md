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

sample_id: n029. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n013-d001", "hypothesis": "The ratio of the latest observation to its same-week-last-year counterpart captures the current flu season's relative intensity. Multiplying this ratio by last year's target-week value yields a forecast that adapts to both seasonal timing and interannual variation. Expected to outperform pure persistence when current-season intensity differs from last year (ratio deviates from 1).", "implementation_instructions": "Read task.json and history.csv, filter to date <= issue_date, sort by date. If empty, predict 0.0. Compute lag_days = (target_end_date - last_obs_date).days. If lag_days <= 28 (short-lag): (1) Compute ref_date = last_obs_date - 364 days; find history row closest to ref_date; if within 7 days and its admissions > 0, set ratio = last_obs / that_admissions. (2) Compute seasonal_target = target_end_date - 364 days; find history row closest to seasonal_target; if within 7 days, prediction = max(0, ratio * that_admissions). Fallbacks: if either seasonal row not found within 7 days, or denominator <= 0, use prediction = max(0, last_obs_admissions). If lag_days > 28 (long-lag): compute seasonal_target = target_end_date - 364 days; find closest history row; if within 7 days, prediction = max(0, that row's admissions); else prediction = max(0, last_obs_admissions). Write result to ./working/prediction.json.", "rationale": "The parent discards the seasonal pattern entirely for short-lag origins, using only recent values. The supplied calendar rows (2023-11-11: 427, 2023-11-25: 534) provide a seasonal anchor, while recent rows (2024-11-09: 182) provide the current intensity signal, enabling a ratio-based adjustment that the parent does not exploit.", "title": "Seasonal ratio method for short-lag origins", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "ratio = 182/427 ≈ 0.426; seasonal target row 2023-11-25 has value 534; forecast ≈ 0.426 × 534 ≈ 227.6"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 564.6714285714286. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Trend-adjusted persistence for short-lag origins in Texas influenza hospital admissions.

Mechanism:
- If the last published observation is within 28 days of target_end_date (short-lag
  origins), we use a trend-adjusted persistence forecast. If the 2-week trend
  (last_obs - obs_2_weeks_ago, i.e. iloc[-3]) is positive, we add half that trend
  to the last observation to capture upward momentum. If the trend is non-positive,
  we fall back to simple persistence (last observation).
- If the last published observation is more than 28 days before target_end_date
  (long-lag origins), we use the same-week-last-year observation (target_end_date
  minus 364 days) as in the parent.
- Fallback: if no history row exists within 7 days of the seasonal target, use the
  last observation. If history is empty, use 0.0.

Note: The planner check references a 1-week change (182 - 95 = 87), but both the
hypothesis ("2-week change") and the implementation instructions ("iloc[-3],
observation 2 weeks ago") specify a 2-week lookback. We implement the 2-week
change as stated in the instructions.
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
            # Short-lag: trend-adjusted persistence
            if len(df) >= 3:
                obs_2_weeks_ago = float(df["admissions"].iloc[-3])
                trend = last_obs_admissions - obs_2_weeks_ago
                if trend > 0:
                    prediction = max(0.0, last_obs_admissions + 0.5 * trend)
                else:
                    prediction = max(0.0, last_obs_admissions)
            else:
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
