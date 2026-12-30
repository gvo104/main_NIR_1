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

sample_id: n057. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n027-d001", "hypothesis": "A single-week observation for the seasonal reference is noisy. Averaging all history observations within ±14 days of the seasonal target and reference dates reduces variance in both the numerator and denominator of the ratio, yielding a more stable seasonal adjustment. Expected effect: smoother ratio estimates reduce over/under-prediction on long-lag origins where the single-point ratio is an outlier.", "implementation_instructions": "Steps: (1) Read task.json and history.csv as in the parent. (2) If lag_days <= 28, use last observation (unchanged). (3) For long-lag: compute seasonal_target = target_end_date - 364d, ref_date = last_obs_date - 364d. (4) seasonal_adm = mean of all history admissions where |date - seasonal_target| <= 14 days. (5) ref_adm = mean of all history admissions where |date - ref_date| <= 14 days. (6) If no observations in either window, fall back to last_obs. (7) If ref_adm > 0: ratio = seasonal_adm / ref_adm; prediction = max(0, last_obs * (1 + 0.2 * (ratio - 1))). Otherwise fall back to last_obs. If history empty, use 0.0. Required inputs: ./input/history.csv, ./input/task.json.", "rationale": "In the long_lag case, the seasonal target 2023-11-18 has value 373, but adjacent weeks 2023-11-11 (427) and 2023-11-25 (534) show high variance around that point. A 3-week average (444.67) better represents the seasonal level than a single week, reducing the chance that an anomalously low or high single week distorts the ratio.", "title": "Multi-week seasonal average for ratio components", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2023-04-29", "2024-04-27"], "expected": "Seasonal numerator is mean of observations within 14d of 2023-11-18 (includes 2023-11-11=427, 2023-11-18=373, 2023-11-25=534, giving ~444.67), so ratio > 373/110 and prediction differs from parent's 221.7; result is finite and nonnegative"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 339}, {"date": "2024-03-30", "admissions": 301}, {"date": "2024-04-06", "admissions": 247}, {"date": "2024-04-13", "admissions": 208}, {"date": "2024-04-20", "admissions": 190}, {"date": "2024-04-27", "admissions": 150}], "calendar_rows": [{"date": "2023-11-18", "admissions": 373}, {"date": "2023-04-29", "admissions": 110}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 516.361038961039. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Damped multiplicative seasonal ratio for long-lag origins in Texas influenza hospital admissions.

Mechanism:
- If the last published observation is within 28 days of target_end_date (short-lag
  origins), the last observation is the best predictor (short-run persistence).
- If the last published observation is more than 28 days before target_end_date
  (long-lag origins), we compute a multiplicative seasonal ratio:
    ratio = seasonal_adm / ref_adm
  where seasonal_adm is the observation closest to (target_end_date - 364 days)
  and ref_adm is the observation closest to (last_obs_date - 364 days).
  The prediction is: last_obs * (1 + 0.2 * (ratio - 1))
  This anchors the seasonal signal to the recent level via a conservative damping
  factor alpha=0.2, avoiding the over-prediction of the parent's additive blend
  which mixed values from different seasonal levels.
- Fallback: if ref_adm is zero or not found, or seasonal_adm is not found,
  use the last observation. If history is empty, use 0.0.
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
            # Long-lag: multiplicative seasonal ratio
            seasonal_target = target_end_date - timedelta(days=364)
            last_obs_seasonal_ref = last_obs_date - timedelta(days=364)

            # Find closest history row within 7 days of seasonal_target
            date_diffs_seasonal = (df["date"] - seasonal_target).abs()
            min_diff_idx_seasonal = date_diffs_seasonal.idxmin()
            min_diff_days_seasonal = date_diffs_seasonal.loc[min_diff_idx_seasonal].days

            seasonal_adm = None
            if min_diff_days_seasonal <= 7:
                seasonal_adm = float(df["admissions"].iloc[min_diff_idx_seasonal])

            # Find closest history row within 7 days of last_obs_seasonal_ref
            date_diffs_ref = (df["date"] - last_obs_seasonal_ref).abs()
            min_diff_idx_ref = date_diffs_ref.idxmin()
            min_diff_days_ref = date_diffs_ref.loc[min_diff_idx_ref].days

            ref_adm = None
            if min_diff_days_ref <= 7:
                ref_adm = float(df["admissions"].iloc[min_diff_idx_ref])

            # Compute prediction using damped multiplicative ratio
            if seasonal_adm is not None and ref_adm is not None and ref_adm > 0:
                ratio = seasonal_adm / ref_adm
                prediction = max(0.0, last_obs_admissions * (1.0 + 0.2 * (ratio - 1.0)))
            else:
                # Fallback: use last observation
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
