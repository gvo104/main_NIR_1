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

sample_id: n028. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n013-d000", "hypothesis": "In short-lag origins (gap ≤ 30 days), the last observation is a strong predictor and seasonal adjustment adds noise. In long-lag origins (gap ≥ 100 days), the last observation is stale and the 1-year seasonal analogue is the dominant signal. A smooth blend weighted by gap_days should outperform both pure persistence (MAE 407.74) and the parent's uniform seasonal approach (MAE 591.96) by preserving persistence strength in the 28 short-lag origins while capturing seasonal signal in the 7 long-lag origins.", "implementation_instructions": "1. Read ./input/task.json for target_end_date. Read ./input/history.csv, parse dates, sort ascending.\n2. If fewer than 5 rows, write median of admissions as prediction and exit.\n3. Compute gap_days = (target_end_date - last_obs_date).days.\n4. persistence_value = admissions of the last row.\n5. Compute seasonal_value: find the history row whose date is closest to (target_end_date - 364 days). If the closest row is within 21 days of that target date, use its admissions. Otherwise, use the median of all admissions.\n6. Compute weight = max(0.0, 1.0 - gap_days / 90.0). This gives weight=1.0 for gap=0, weight=0.84 for gap=14, weight=0.0 for gap>=90.\n7. prediction = weight * persistence_value + (1.0 - weight) * seasonal_value.\n8. Fallback: if prediction is not finite or negative, use median of all admissions.\n9. Write {\"prediction\": float(prediction)} to ./working/prediction.json.", "rationale": "The persistence baseline (n000, MAE 407.74) outperforms all seasonal methods in the ancestor path, including the parent (n013, MAE 591.96). This indicates that in the majority of origins (28/35 with 14-day gap), the last value is the best predictor. However, in the 7 long-lag origins (161-203 day gap), a stale April value cannot predict a November flu peak, so the seasonal analogue should dominate there.", "title": "Lag-adaptive persistence-seasonal blend", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2023-11-25"], "expected": "gap=14 days so weight=0.844; prediction = 0.844*347 + 0.156*701 ≈ 402, which is closer to 347 (last obs) than to 701 (1-year analogue). Prediction should be in range [350, 450]."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}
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
