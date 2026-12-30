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

sample_id: n027. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n012-d001", "hypothesis": "A multiplicative seasonal ratio (seasonal_target / same_week_last_year_of_last_obs) captures the seasonal shape while anchoring to the recent level. With a conservative damping factor alpha=0.2, the prediction stays near persistence while incorporating directional seasonal information, avoiding the over-prediction of the parent's additive blend.", "implementation_instructions": "Read task.json and history.csv as before. If no rows, prediction = 0.0. Compute lag_days = (target_end_date - last_obs_date).days. If lag_days <= 28: prediction = max(0, last_obs). Else (long-lag): compute seasonal_target = target_end_date - 364 days; find closest history row within 7 days of seasonal_target (seasonal_adm). Compute last_obs_seasonal_ref = last_obs_date - 364 days; find closest history row within 7 days (ref_adm). If ref_adm > 0 and seasonal_adm is found: ratio = seasonal_adm / ref_adm; prediction = max(0, last_obs * (1 + 0.2*(ratio - 1))). Else fallback to last_obs. Fallback for zero denominators: if ref_adm == 0 or not found, use last_obs. Clamp to nonnegative finite.", "rationale": "The parent's additive blend (0.6*373 + 0.4*150 = 283.8) over-predicts because it mixes values from different seasonal levels. A multiplicative ratio (373/110 = 3.39) anchored to the last observation's own seasonal context (110 in April 2023) provides a principled seasonal multiplier that scales with the recent level rather than adding a fixed seasonal offset.", "title": "Damped multiplicative seasonal ratio for long-lag origins", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "prediction equals 150 * (1 + 0.2*(373/110 - 1)) = 150 * 1.4782 ≈ 221.7 (multiplicative seasonal adjustment applied to last observation)"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 339}, {"date": "2024-03-30", "admissions": 301}, {"date": "2024-04-06", "admissions": 247}, {"date": "2024-04-13", "admissions": 208}, {"date": "2024-04-20", "admissions": 190}, {"date": "2024-04-27", "admissions": 150}], "calendar_rows": [{"date": "2023-11-18", "admissions": 373}, {"date": "2023-04-29", "admissions": 110}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 521.0114285714286. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Damped seasonal blend for long-lag origins in Texas influenza hospital admissions.

Mechanism:
- If the last published observation is within 28 days of target_end_date (short-lag
  origins, 28 of 35), the last observation is the best predictor (short-run persistence).
- If the last published observation is more than 28 days before target_end_date
  (long-lag origins, 7 of 35 with 161-203 day gaps), we blend 60% of the
  same-week-last-year observation (target_end_date minus 364 days) with 40% of the
  last observation. This damps the seasonal signal to reduce systematic
  over-prediction observed when using the pure seasonal value alone.
- Fallback: if no history row exists within 7 days of the seasonal target, use the
  last observation. If history is empty, use 0.0.

This improves over the parent (pure seasonal value) by reducing over-prediction on
long-lag origins where the seasonal value tends to be ~78 units too high on average.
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
            # Long-lag: blend seasonal (60%) and last observation (40%)
            seasonal_target = target_end_date - timedelta(days=364)

            # Find the row in history whose date is closest to seasonal_target
            date_diffs = (df["date"] - seasonal_target).abs()
            min_diff_idx = date_diffs.idxmin()
            min_diff_days = date_diffs.loc[min_diff_idx].days

            if min_diff_days <= 7:
                seasonal_admissions = float(df["admissions"].iloc[min_diff_idx])
                prediction = max(
                    0.0, 0.6 * seasonal_admissions + 0.4 * last_obs_admissions
                )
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
