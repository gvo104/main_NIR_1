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

sample_id: n030. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n014-d000", "hypothesis": "Averaging the year-over-year ratio over the last 3 weeks instead of using only the last week's ratio reduces noise in the scaling factor, particularly when individual weekly counts are low (e.g., 2, 1, 5 in early October). This should reduce MAE on the 28 short-lag origins by producing a more stable estimate of seasonal intensity drift.", "implementation_instructions": "1. Read history.csv and task.json as before. 2. Compute target_lag = (target_end_date - last_obs_date).days. 3. If target_lag <= 56: (a) Find A = closest history value to (target_end_date - 365 days) within 42 days. (b) For each of the last 3 observations (dates d1, d2, d3), find its analogue (di - 365 days, closest within 42 days) with value Bi. (c) Compute ratios ri = value_i / Bi for each i where Bi > 0. (d) If at least 2 valid ratios exist, ratio = mean(valid ratios), clamped to [0.2, 5.0]. Prediction = A * ratio. (e) If fewer than 2 valid ratios, fall back to parent's single-week logic. 4. If target_lag > 56: prediction = A (same as parent). 5. Fallback: if A is None, use last_obs_value. 6. Clamp to max(0, prediction); ensure finite. Required inputs: history.csv, task.json. No new dependencies.", "rationale": "The parent uses a single-point ratio (34/54 ≈ 0.63 for the short_lag case). The recent rows show high variance in early-season values (2, 1, 5, 12) before the upswing to 27, 34. A 3-week average ratio smooths this noise while still capturing the seasonal trend, and the last 3 weeks (12, 27, 34) are all in the same upswing phase, making their ratios more mutually consistent.", "title": "Multi-week ratio averaging for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"], "expected": "Prediction equals A * mean(r1, r2, r3) where A is closest to 2023-11-23 (value 102 at 2023-11-25), r1=12/analogue(2023-10-26), r2=27/analogue(2023-11-02), r3=34/analogue(2023-11-09≈2023-11-11=54). Result is positive, finite, and differs from parent's 102*(34/54)≈64.2."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 261.26007257975914. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Analogue with year-over-year ratio correction for weekly Illinois influenza hospital admissions.

Mechanism:
1. Compute analogue_date = target_end_date - 365 days.
2. Find the closest row in history to analogue_date (within 42 days); call its value A.
3. Compute target_lag = (target_end_date - last_obs_date).days.
4. If target_lag <= 56: find the last observation's own analogue (last_obs_date - 365, closest row within 42 days); call its value B.
5. If B > 0: ratio = last_obs_value / B; clamp ratio to [0.2, 5.0]; prediction = A * ratio.
6. If B == 0 or no valid analogue for the last observation: prediction = A (raw analogue).
7. If target_lag > 56: prediction = A (no ratio correction; the last observation is in a different season).
8. Fallback: if no analogue A exists within 42 days, use the last observation value.
9. Clamp to max(0, prediction); ensure finite.

Rationale: When the current flu season's intensity differs from last year's, the raw analogue
is systematically biased. Scaling the target's analogue by the ratio of the most recent
observation to its own analogue corrects for this drift. This is expected to reduce MAE
primarily on the short-lag origins where the last observation shares the target's season position.

Control check (sample n014):
- target_end_date = 2024-11-23, last_obs = 2024-11-09 (34 admissions)
- target_lag = 14 days <= 56
- A: analogue_date = 2023-11-23, closest is 2023-11-25 (102), diff=2 days
- B: last_obs analogue = 2023-11-09, closest is 2023-11-11 (54), diff=2 days
- ratio = 34/54 ≈ 0.63, prediction = 102 * 0.63 ≈ 64.2
"""

import json
import os

import numpy as np
import pandas as pd


def find_closest_analogue(df, target_date, max_days=42):
    """Find the row in df closest to target_date within max_days.
    Returns (value, date_diff_days) or (None, None) if no match."""
    date_diffs = (df["date"] - target_date).abs()
    idx = date_diffs.idxmin()
    min_diff_days = date_diffs.iloc[idx].days
    if min_diff_days <= max_days:
        return float(df["admissions"].iloc[idx]), min_diff_days
    return None, None


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    last_obs_date = df["date"].iloc[-1]
    last_obs_value = float(df["admissions"].iloc[-1])

    # Step 2: Compute analogue for target
    analogue_date = target_end_date - pd.Timedelta(days=365)
    A, A_diff = find_closest_analogue(df, analogue_date, max_days=42)

    if A is None:
        # Step 8: Fallback - no adequate analogue for target
        prediction = last_obs_value
    else:
        # Step 3: Compute target lag
        target_lag = (target_end_date - last_obs_date).days

        if target_lag <= 56:
            # Step 4: Find last observation's own analogue
            last_analogue_date = last_obs_date - pd.Timedelta(days=365)
            B, B_diff = find_closest_analogue(df, last_analogue_date, max_days=42)

            if B is not None and B > 0:
                # Step 5: Apply ratio correction
                ratio = last_obs_value / B
                ratio = np.clip(ratio, 0.2, 5.0)
                prediction = A * ratio
            else:
                # Step 6: B == 0 or no valid analogue for last obs
                prediction = A
        else:
            # Step 7: target_lag > 56, no ratio correction
            prediction = A

    # Step 9: Clamp and ensure finite
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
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
