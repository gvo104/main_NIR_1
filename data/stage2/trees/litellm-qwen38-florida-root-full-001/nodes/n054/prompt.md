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

sample_id: n054. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n026-d000", "hypothesis": "When recent admissions are highly volatile (high CV), the persistence component is unreliable and the seasonal analogue should carry more weight. Shifting the blend toward the analogue when CV of the last 4 weeks exceeds 0.5 should reduce MAE on the 28 short-lag origins where the parent uses a fixed 0.7/0.3 split.", "implementation_instructions": "1. Read task.json and history.csv as in the parent.\n2. Compute lag_days as before.\n3. If lag_days <= 28 (short-lag path):\n   a. Take the last min(4, n_rows) observations.\n   b. Compute mean and std of those values. If std == 0 or n < 2, set cv = 0.\n   c. Otherwise cv = std / max(mean, 1).\n   d. Compute weight_persistence = 0.8 - 0.4 * min(cv, 1.0). This ranges from 0.8 (cv=0) to 0.4 (cv>=1).\n   e. Compute analogue_value using the parent's 14-day window logic (mean of rows within 14 days of target_end_date - 364 days; fallback to closest within 21 days; fallback to persistence if none).\n   f. prediction = weight_persistence * persistence + (1 - weight_persistence) * analogue_value.\n4. If lag_days > 28 (long-lag path): keep parent's logic (0.3*persistence + 0.7*analogue).\n5. Clip to 0, check finiteness, write output.\nFallback: if fewer than 2 rows, predict 0.0.", "rationale": "In the short_lag case, the last 6 values are [53,17,135,113,101,347] with CV≈0.97, indicating extreme volatility. The parent's fixed 0.7 weight on persistence (347) underweights the analogue (701 at 2023-11-25), which is likely a better anchor for the peak-season target. The parent (n026, MAE 354.92) is nearly identical to n012 (353.51), suggesting the blend weights are not optimally calibrated to data conditions.", "title": "Variance-adaptive blend weight for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "CV of last 4 values [135,113,101,347] is ~0.53, so weight_persistence = 0.8 - 0.4*0.53 ≈ 0.59 (< 0.7). Prediction = 0.59*347 + 0.41*701 ≈ 532, which is greater than the parent's 453."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 354.91828571428573. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Multi-week seasonal window analogue for weekly Florida influenza hospital admissions.

Mechanism:
1. Compute the lag: lag_days = (target_end_date - last_obs_date).days
2. Compute persistence: the last observed admissions value.
3. Compute the annual analogue date: target_end_date - 364 days (preserving day-of-week).
4. Find all rows in history with |date - analogue_date| <= 14 days.
   - If 2 or more rows found: analogue_value = mean of their admissions.
   - If exactly 1 row found: analogue_value = that row's admissions.
   - If 0 rows within 14 days but some within 21 days: use the closest row (parent behavior).
   - If 0 rows within 21 days: fallback to persistence.
5. Blend based on lag:
   - Short lag (<= 28 days): 0.7 * persistence + 0.3 * analogue
   - Long lag (> 28 days): 0.3 * persistence + 0.7 * analogue
6. Clip to 0.0, check finiteness.

Rationale: Averaging 2-3 weeks around the analogue date reduces single-week noise
in the seasonal reference, producing a more stable analogue estimate. This is
most impactful for short-lag origins where the analogue contributes 30% of the
prediction and the closest single point may be an outlier relative to neighbors.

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
    if n_rows < 2:
        prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Step 1: Compute lag
    last_obs_date = df["date"].iloc[-1]
    lag_days = (target_end_date - last_obs_date).days

    # Step 2: Persistence
    persistence = float(df["admissions"].iloc[-1])

    # Step 3: Annual analogue date (364 days = 52 weeks, preserves day-of-week)
    analogue_date = target_end_date - pd.Timedelta(days=364)

    # Step 4: Find all rows within 14 days of analogue_date
    date_diffs = (df["date"] - analogue_date).abs()
    within_14 = date_diffs <= pd.Timedelta(days=14)
    window_14_indices = df.index[within_14].tolist()

    if len(window_14_indices) >= 1:
        # Use mean of all rows within the 14-day window
        analogue_value = float(df.loc[window_14_indices, "admissions"].mean())
    else:
        # No rows within 14 days; check within 21 days (parent fallback)
        within_21 = date_diffs <= pd.Timedelta(days=21)
        window_21_indices = df.index[within_21].tolist()

        if len(window_21_indices) == 0:
            # No row close enough, use persistence
            prediction = persistence
            prediction = max(0.0, prediction)
            if not np.isfinite(prediction):
                prediction = 0.0
            os.makedirs("./working", exist_ok=True)
            with open("./working/prediction.json", "w") as f:
                json.dump({"prediction": prediction}, f)
            return
        else:
            # Use the closest row within 21 days (same as parent)
            min_diff_idx = int(date_diffs.idxmin())
            analogue_value = float(df.loc[min_diff_idx, "admissions"])

    # Step 5: Blend based on lag
    if lag_days <= 28:
        prediction = 0.7 * persistence + 0.3 * analogue_value
    else:
        prediction = 0.3 * persistence + 0.7 * analogue_value

    # Step 6: Safety check
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = max(0.0, persistence)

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
