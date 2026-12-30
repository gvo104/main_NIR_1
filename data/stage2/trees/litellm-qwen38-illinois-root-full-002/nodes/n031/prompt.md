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

sample_id: n031. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n014-d001", "hypothesis": "For the 7 long-lag origins (target 5-7 months ahead), the raw last-year analogue ignores whether the current flu season is stronger or weaker than last year's. Scaling the analogue by the ratio of the current season's peak to last year's peak at the same calendar window captures this season-level intensity shift, which the parent's point-level ratio cannot access when the last observation is in a different season.", "implementation_instructions": "1. Read history.csv and task.json. 2. Compute target_lag. 3. Find A = closest history value to (target_end_date - 365) within 42 days. If A is None, fall back to last_obs_value. 4. If target_lag <= 56: use parent's logic (single-week ratio). 5. If target_lag > 56: (a) Identify the current season window: the most recent contiguous block of observations where the season is active (use the last 26 weeks of history as a proxy). (b) Find current_peak = max admissions in this window. (c) Find the same calendar window shifted back 365 days in history; find prior_peak = max admissions in that window. (d) If prior_peak > 0: season_ratio = current_peak / prior_peak, clamped to [0.3, 3.0]. Prediction = A * season_ratio. (e) If prior_peak == 0 or window not found: prediction = A (raw analogue fallback). 6. Clamp to max(0, prediction); ensure finite. Required inputs: history.csv, task.json. No new dependencies.", "rationale": "In the long_lag case, the last observation (2024-04-27, value 86) is from the 2023-24 season peak period, while the target (2024-11-16) is in the next season. The parent falls back to the raw analogue (72 at 2023-11-18) with no correction. But the 2023-24 season peaked at 216 (2024-03-23), and if the 2022-23 season peak was lower, the November 2024 values are likely higher than the November 2023 analogue suggests.", "title": "Season-peak ratio scaling for long-lag origins", "check": {"case_id": "long_lag", "observation_dates": ["2024-03-23", "2023-11-18"], "expected": "Branch: target_lag=203 > 56, season-peak scaling applied. A=72 (2023-11-18). current_peak=216 (2024-03-23). prior_peak = max admissions in the 2022-23 season's same calendar window (found in history). Prediction = 72 * clamp(216/prior_peak, 0.3, 3.0). Result is positive, finite, and differs from raw analogue 72."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 216}, {"date": "2024-03-30", "admissions": 204}, {"date": "2024-04-06", "admissions": 182}, {"date": "2024-04-13", "admissions": 186}, {"date": "2024-04-20", "admissions": 122}, {"date": "2024-04-27", "admissions": 86}], "calendar_rows": [{"date": "2023-11-18", "admissions": 72}, {"date": "2023-04-29", "admissions": 19}]}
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
