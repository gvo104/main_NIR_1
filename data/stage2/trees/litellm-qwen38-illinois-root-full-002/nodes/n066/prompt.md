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

sample_id: n066. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n032-d000", "hypothesis": "The ratio of the last observation to its last-year counterpart captures this year's relative intensity. Applying that ratio to the target's last-year value projects current intensity along the seasonal curve. Expected to outperform the parent's fixed 80/20 additive blend when there is meaningful seasonal movement (rising or falling) between the last observation date and the target date, because it adapts the seasonal adjustment to the actual trajectory rather than using a fixed weight.", "implementation_instructions": "1. Read ./input/task.json for target_end_date; read ./input/history.csv, sort by date.\n2. Compute last_obs = last row's admissions; last_obs_date = last row's date.\n3. Compute target_analogue_date = target_end_date - 365 days. Find the row in history with date closest to target_analogue_date within 42 days; call its value A_target. If no row within 42 days, A_target = last_obs.\n4. Compute last_obs_analogue_date = last_obs_date - 365 days. Find the row in history with date closest to last_obs_analogue_date within 42 days; call its value A_last. If no row within 42 days, A_last = last_obs.\n5. If A_last > 0: ratio = last_obs / A_last; prediction = ratio * A_target.\n6. Fallback (A_last <= 0 or not found): prediction = 0.8 * last_obs + 0.2 * A_target (parent's method).\n7. Clamp: prediction = max(0.0, prediction). Ensure finite.\n8. Write {\"prediction\": prediction} to ./working/prediction.json.", "rationale": "The parent (MAE 239.78) only modestly improves over pure persistence (275.23), suggesting the fixed 20% analogue weight does not adequately capture seasonal trajectory. In the short_lag case, last year's values grew from 54 (Nov 11) to 102 (Nov 25), a ~89% increase over two weeks. The parent's additive blend (47.6) does not reflect this growth; the ratio approach (64.2) does.", "title": "Seasonal Ratio (Multiplicative Seasonal Scaling)", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "Ratio branch taken: A_last=54>0, so prediction=(34/54)*102≈64.2, which exceeds the parent's 47.6 because last year's seasonal curve rose from 54 to 102 over the two-week window."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 239.77714285714288. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Recency-anchored blend (80/20) for weekly Illinois influenza hospital admissions.

Mechanism:
1. Read task.json for target_end_date and history.csv for observations.
2. Compute analogue_date = target_end_date - 365 days.
3. Find the closest row within 42 days of analogue_date; call its value A.
   Fallback if no row within 42 days: A = last observation value.
4. Compute target_lag = (target_end_date - last_obs_date).days.
5. If target_lag <= 30: prediction = 0.8 * last_obs + 0.2 * A.
6. If target_lag > 30: prediction = A (pure seasonal naive).
7. Clamp to max(0, prediction); ensure finite.
8. Write to ./working/prediction.json.

Rationale: The persistence baseline (last observation, MAE 275.23) outperformed
the parent's 50/50 blend with recent 4-week mean (MAE 342.96), indicating the
analogue receives too much weight at short horizons. Shifting to 80% last
observation + 20% analogue should reduce MAE on the 28 short-lag origins while
preserving long-lag behavior (where the analogue is used alone).

Deviations from parent: The parent used 0.5 * A + 0.5 * mean(last 4 obs). This
implementation uses 0.8 * last_obs (single most recent value) + 0.2 * A, giving
dominant weight to the most recent observation while retaining a small seasonal
correction.
"""

import json
import os

import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    last_obs = float(df["admissions"].iloc[-1])
    last_obs_date = df["date"].iloc[-1]

    # Step 2-3: Compute analogue
    analogue_date = target_end_date - pd.Timedelta(days=365)
    date_diffs = (df["date"] - analogue_date).abs()
    idx = date_diffs.idxmin()
    min_diff_days = date_diffs.iloc[idx].days

    if min_diff_days <= 42:
        A = float(df["admissions"].iloc[idx])
    else:
        # Fallback: use last observation if no adequate analogue exists
        A = last_obs

    # Step 4: Compute target lag in days
    target_lag = (target_end_date - last_obs_date).days

    # Step 5-6: Blend or use pure analogue based on lag
    if target_lag <= 30:
        prediction = 0.8 * last_obs + 0.2 * A
    else:
        prediction = A

    # Step 7: Clamp to nonnegative and ensure finite
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = 0.0

    # Step 8: Write output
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
