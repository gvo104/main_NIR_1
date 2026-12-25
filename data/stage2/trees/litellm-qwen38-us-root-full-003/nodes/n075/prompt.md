# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly US influenza hospital admissions.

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
- 2022-10-01,891
- 2022-10-08,1276
- 2022-10-15,1618
- 2024-04-13,3957
- 2024-04-20,2860
- 2024-04-27,2337

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n075. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n036-d001", "hypothesis": "For short-lag origins (gap ≤ 28 days), multiplying the last observation by the ratio of last year's target-week value (A) to last year's equivalent-of-last-obs value (B) captures the 1-4 week seasonal drift (ramp-up or ramp-down) that pure persistence ignores. This should reduce MAE on the 28 short-lag origins during seasonal transition periods (Oct-Apr).", "implementation_instructions": "Read history.csv sorted by date, and task.json for target_end_date. Let last_obs_date and last_obs_value be the last row. Compute gap_days = (target_end_date - last_obs_date).days. If gap_days <= 28: compute target_last_year = target_end_date - 364 days; find A = admissions of the row whose date is closest to target_last_year. Compute ref_last_year = last_obs_date - 364 days; find B = admissions of the row whose date is closest to ref_last_year. If B > 0 and finite: prediction = last_obs_value * (A / B). Else: prediction = last_obs_value (fallback to persistence). If gap_days > 28: prediction = last_obs_value (persistence for long-lag). Clamp prediction to max(0, prediction). If not finite, set to 0.0. Required inputs: ./input/history.csv, ./input/task.json. Fallback for missing prior-year data (B <= 0 or not found): use persistence (last_obs_value).", "rationale": "In the short_lag case, the last observation (2024-11-09, 2516) is mid-ramp-up. Last year's target-week analogue (2023-11-25, 4387) was 1.58x the last-year equivalent of the last obs (2023-11-11, 2776). Pure persistence would underpredict by ~1450 admissions; the ratio-adjusted forecast (~3975) tracks the seasonal trajectory.", "title": "Seasonal Ratio Adjustment for Short-Lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "prediction > 2516 (the persistence value), because A (obs closest to 2023-11-24, which is 2023-11-25 with 4387) divided by B (obs closest to 2023-11-09, which is 2023-11-11 with 2776) gives ratio > 1, so prediction = 2516 * 4387/2776 ≈ 3975"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6621.542857142857. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Short-Lag Persistence for weekly US influenza hospital admissions.

Mechanism:
- Short-lag regime (target within 28 days of last observation): Use the last
  observation value directly as the prediction (persistence baseline).
  This replaces the parent's OLS linear trend extrapolation, which was shown
  to add noise and increase MAE on 28 of 35 origins.
- Long-lag regime (target > 28 days from last observation): Bounded seasonal
  ratio scaling (unchanged from parent):
  (1) Find annual analogue: observation closest to target_end_date - 364 days -> A
  (2) Find comparable prior-year point: observation closest to (last_obs_date - 364 days) -> B
  (3) If B > 0 and finite: raw_ratio = last_obs_value / B,
      adjusted_ratio = clip(raw_ratio, 0.5, 2.0), prediction = A * adjusted_ratio
  (4) If B is zero or not finite: prediction = A (fallback to raw annual analogue)
  (5) Clamp to max(0, prediction)

The key deviation from the parent is replacing the OLS linear trend in the
short-lag branch with simple persistence (last observation value). The parent
achieved MAE 7475.63; the persistence baseline (n000) achieved MAE 6332.71.
Since the only difference in the short-lag regime is trend vs. persistence,
and 28/35 origins use that branch, eliminating trend extrapolation error
should reduce overall MAE.

Applicability: Best for short-lag origins where the most recent observation
is a reasonable proxy for the target week (low seasonal drift over 1-4 weeks).
The long-lag branch handles seasonal extrapolation for origins where the last
observation is far from the target date.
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

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    n = len(history)

    if n == 0:
        prediction = 0.0
    elif n < 3:
        prediction = float(history["admissions"].iloc[-1])
    else:
        last_obs_date = history["date"].iloc[-1]
        last_obs_value = float(history["admissions"].iloc[-1])
        gap_days = (target_end_date - last_obs_date).days

        if gap_days > 28:
            # Long-lag: Bounded seasonal ratio scaling
            # Step 1: Annual analogue - observation closest to target_end_date - 364 days
            target_last_year = target_end_date - pd.Timedelta(days=364)
            diffs_a = (history["date"] - target_last_year).abs()
            idx_a = diffs_a.idxmin()
            A = float(history["admissions"].iloc[idx_a])

            # If A is missing or not finite, fallback to last_value
            if not np.isfinite(A):
                A = last_obs_value

            # Step 2: Comparable prior-year point - observation closest to last_obs_date - 364 days
            last_obs_last_year = last_obs_date - pd.Timedelta(days=364)
            diffs_b = (history["date"] - last_obs_last_year).abs()
            idx_b = diffs_b.idxmin()
            B = float(history["admissions"].iloc[idx_b])

            # Step 3 & 4: Apply bounded ratio scaling or fallback
            if B > 0 and np.isfinite(B):
                raw_ratio = last_obs_value / B
                adjusted_ratio = float(np.clip(raw_ratio, 0.5, 2.0))
                prediction = A * adjusted_ratio
            else:
                prediction = A

            # Step 5: Clamp to non-negative
            prediction = max(0.0, prediction)
        else:
            # Short-lag: Persistence (last observation value)
            prediction = last_obs_value

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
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
