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

sample_id: n029. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n013-d001", "hypothesis": "The parent scales a seasonal reference by a damped ratio of recent-to-baseline level. An alternative is to start from the current level (exponentially weighted to capture trend) and multiply by a seasonal position ratio (target season level / current season level estimated from all available years). This captures both the current trajectory and the expected seasonal shift without the crude 0.5+0.5 damping that under-corrects in strong seasonal transitions.", "implementation_instructions": "1. Read ./input/task.json for target_end_date. Read ./input/history.csv, parse dates, sort ascending.\n2. If fewer than 10 rows, write median of admissions as prediction and exit.\n3. Estimate current_level via exponential weighted average of all admissions with half-life = 28 days. Weight for observation i: w_i = 0.5^((last_date - date_i).days / 28). current_level = sum(w_i * admissions_i) / sum(w_i).\n4. Estimate seasonal position ratio:\n   a. target_analogue_date = target_end_date - 364 days. Find the history row closest to this date (within 21 days). Call its value target_seasonal.\n   b. current_analogue_date = last_obs_date - 364 days. Find the history row closest to this date (within 21 days). Call its value current_seasonal.\n   c. If both found and current_seasonal > 0: seasonal_ratio = target_seasonal / current_seasonal.\n   d. If current_seasonal == 0 or not found: seasonal_ratio = 1.0.\n   e. Cap seasonal_ratio at [0.2, 5.0] to prevent extreme values.\n5. prediction = current_level * seasonal_ratio.\n6. Fallback: if prediction is not finite or negative, use median of all admissions.\n7. Write {\"prediction\": float(prediction)} to ./working/prediction.json.", "rationale": "The parent's damped ratio (0.5 + 0.5*ratio) caps the scaling at 1.0*(1+ratio)/2, which under-corrects when the seasonal transition is large (e.g., April-to-November ratio of ~4.8 in the long_lag case). The n005 result (MAE 529) shows the ratio approach has promise, but the parent's window averaging around analogue dates (n013, MAE 592) degraded performance, indicating that exact seasonal positions are more reliable than smoothed windows.", "title": "Exponentially-weighted level with seasonal position ratio", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "current_level ≈ 280-300 (EWMA of recent April values). target_seasonal = 652 (2023-11-18), current_seasonal = 137 (2023-04-29), ratio ≈ 4.76 capped to 4.76. prediction ≈ 290*4.76 ≈ 1380. Prediction should be > 500, well above the last observation of 266, reflecting the April-to-November seasonal increase."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 591.9588360098141. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Multi-reference seasonal local-mean ensemble for weekly Florida influenza hospital admissions.

Mechanism:
1. Compute the 1-year analogue date (target_end_date - 364 days) and the 2-year
   analogue date (target_end_date - 728 days).
2. For each analogue date, find all history rows within a +/-14-day window and
   average their admissions to form a local seasonal reference. This smooths
   week-to-week noise compared to a single-point analogue.
3. Blend the two local references: 0.6*local_1 + 0.4*local_2 if both available.
4. Scale the seasonal reference by a damped ratio of this year's recent level
   to last year's same-period level (ref_date = last_obs_date - 364 days).
   The damped ratio = 0.5 + 0.5*(recent_mean/baseline_mean) prevents extreme
   scaling while capturing year-to-year intensity shifts.
5. prediction = seasonal_ref * damped_ratio.

Applicability: Works in both short-lag and long-lag regimes. In long-lag where
recent data is stale (up to 203 days), the seasonal position from last year is
the dominant signal, and the ratio adjustment captures whether the current season
is running stronger or weaker than the prior year. The local window averaging
reduces variance when the exact analogue date has an atypical value.

Fallbacks:
- If history has fewer than 10 rows, use the median of all observations.
- If no rows found in either analogue window, use median of all admissions as seasonal_ref.
- If baseline_mean == 0, damped ratio = 1.0.
- If prediction is not finite or negative, use median.

No material deviation from the assigned direction.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task.json for target_end_date
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    # Fallback: insufficient history
    if n_rows < 10:
        prediction = float(df["admissions"].median())
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Step 2: 1-year analogue with local window
    analogue_date_1 = target_end_date - pd.Timedelta(days=364)
    window_1 = (df["date"] - analogue_date_1).abs() <= pd.Timedelta(days=14)
    rows_in_window_1 = df[window_1]
    if len(rows_in_window_1) > 0:
        local_1 = float(rows_in_window_1["admissions"].mean())
    else:
        local_1 = np.nan

    # Step 3: 2-year analogue with local window
    analogue_date_2 = target_end_date - pd.Timedelta(days=728)
    window_2 = (df["date"] - analogue_date_2).abs() <= pd.Timedelta(days=14)
    rows_in_window_2 = df[window_2]
    if len(rows_in_window_2) > 0:
        local_2 = float(rows_in_window_2["admissions"].mean())
    else:
        local_2 = np.nan

    # Step 4: Blend seasonal references
    if np.isfinite(local_1) and np.isfinite(local_2):
        seasonal_ref = 0.6 * local_1 + 0.4 * local_2
    elif np.isfinite(local_1):
        seasonal_ref = local_1
    elif np.isfinite(local_2):
        seasonal_ref = local_2
    else:
        seasonal_ref = float(df["admissions"].median())

    # Step 5: Compute damped level ratio
    n_recent = min(4, n_rows)
    recent_mean = float(df["admissions"].iloc[-n_recent:].mean())

    ref_date = df["date"].iloc[-1] - pd.Timedelta(days=364)
    ref_date_diffs = (df["date"] - ref_date).abs()
    n_baseline = min(4, n_rows)
    baseline_indices = ref_date_diffs.nsmallest(n_baseline).index
    baseline_mean = float(df.loc[baseline_indices, "admissions"].mean())

    if baseline_mean > 0:
        ratio = recent_mean / baseline_mean
        damped = 0.5 + 0.5 * ratio
    else:
        damped = 1.0

    # Step 6: Final prediction
    prediction = seasonal_ref * damped

    # Step 7: Safety check
    if not np.isfinite(prediction) or prediction < 0:
        prediction = float(df["admissions"].median())

    # Step 9: Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(prediction)}, f)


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
