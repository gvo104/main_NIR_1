# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly New York influenza hospital admissions.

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
- 2022-10-01,28
- 2022-10-08,38
- 2022-10-15,48
- 2024-04-13,366
- 2024-04-20,217
- 2024-04-27,163

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n011. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n004-d001", "hypothesis": "The seasonal ratio can be noisy when recent_last_year is small (early season) or when the ratio is extreme. Taking the geometric mean of the seasonal-ratio prediction and the last observed value (persistence) produces a more conservative, lower-variance estimate that reduces MAE when the ratio over- or under-shoots.", "implementation_instructions": "1. Read history.csv and task.json as in the parent. 2. Compute gap_days = (target_end_date - last_date).days. 3. If gap_days <= 28 (short-lag branch): a) Compute seasonal_ratio_pred exactly as the parent: find seasonal_val (closest obs to target_end_date - 364d) and recent_last_year (closest obs to last_date - 364d). If recent_last_year > 0: seasonal_ratio_pred = seasonal_val * (last_val / recent_last_year). Else: seasonal_ratio_pred = last_val. b) persistence = last_val. c) prediction = sqrt(max(seasonal_ratio_pred, 0) * max(persistence, 1)). The max(...,1) on persistence avoids log(0) if last_val is 0. 4. If gap_days > 28 (long-lag branch): use seasonal naive as the parent does (closest obs to target_end_date - 364d). 5. Clamp final prediction to max(0, prediction). 6. Fallback: if the history has fewer than 2 rows, prediction = max(last_val, 0). Write to ./working/prediction.json.", "rationale": "In the short_lag case, the ratio is 55/88 = 0.625, giving a prediction of 111.25. The last observed value is 55. The geometric mean sqrt(111.25 * 55) ≈ 78.2 sits between the two, providing a hedge. Across the 28 short-lag origins, cases where the ratio is extreme (very high or very low) will benefit most from this dampening effect, reducing tail errors that inflate MAE.", "title": "Geometric mean of seasonal ratio and persistence", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "Prediction equals sqrt(111.25 * 55) ≈ 78.2, which is the geometric mean of the seasonal-ratio value (178*55/88) and the last observed value (55)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 334.0398536576485. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal-ratio short-lag forecast for weekly NY influenza admissions.

Mechanism:
  - If the gap between the last observed date and target_end_date is <= 28 days (short-lag branch):
    1. Compute target_last_year = target_end_date - 364 days.
    2. Find the observation closest to target_last_year; call its value seasonal_val.
    3. Compute last_obs_last_year = last_date - 364 days.
    4. Find the observation closest to last_obs_last_year; call its value recent_last_year.
    5. If recent_last_year > 0: ratio = last_val / recent_last_year; prediction = seasonal_val * ratio.
    6. Else (fallback): prediction = last_val (persistence).
    7. Clamp to max(0, prediction).
  - If gap > 28 days (long-lag branch): seasonal naive (value closest to target_end_date - 364 days).

Applicability:
  - Short gaps (<= 28 days): The seasonal-ratio method incorporates the seasonal trajectory
    shape while adjusting for year-over-year intensity, reducing underprediction during
    rising phases and overprediction during declining phases.
  - Long gaps (> 28 days): The last observation is from a different seasonal phase,
    so we anchor to the same calendar period last year.

Deviation from plan: None. The implementation follows the direction exactly.
"""

import json
import os
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    last_date = df["date"].iloc[-1]
    last_val = df["admissions"].iloc[-1]

    gap_days = (target_end_date - last_date).days

    if gap_days <= 28:
        # Short-lag branch: seasonal-ratio method
        target_last_year = target_end_date - pd.Timedelta(days=364)

        # Find observation closest to target_last_year
        diffs_seasonal = (df["date"] - target_last_year).abs()
        idx_seasonal = diffs_seasonal.idxmin()
        seasonal_val = float(df["admissions"].iloc[idx_seasonal])

        # Find observation closest to last_date - 364 days
        last_obs_last_year = last_date - pd.Timedelta(days=364)
        diffs_recent = (df["date"] - last_obs_last_year).abs()
        idx_recent = diffs_recent.idxmin()
        recent_last_year = float(df["admissions"].iloc[idx_recent])

        if recent_last_year > 0:
            ratio = float(last_val) / recent_last_year
            prediction = seasonal_val * ratio
        else:
            # Fallback: persistence
            prediction = float(last_val)
    else:
        # Long-lag branch: seasonal naive
        target_last_year = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - target_last_year).abs()
        idx = diffs.idxmin()
        prediction = float(df["admissions"].iloc[idx])

    # Clamp to nonnegative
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
