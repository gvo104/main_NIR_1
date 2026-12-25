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

sample_id: n063. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n030-d001", "hypothesis": "For 161-203-day leads, the last observed week can encode the current season's scale, while last year's same-lag-to-target ratio can encode seasonal growth. Scaling the last-year target by the current observation relative to last-year same-lag should improve the seven long-lag origins when current and prior-year same-lag levels differ.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv. Keep rows with date <= issue_date, sort by date. If empty, output 0.0; if one row, use that value as a finite fallback. Keep the parent's short-lag branch unchanged for gap_days <= 28. For gap_days > 28, compute last_obs_date and last_obs from the final row, target_analogue_date = target_end_date - 364 days, and same_lag_analogue_date = last_obs_date - 364 days. Find the nearest row to each analogue date, choosing the earlier date on ties, and mark valid if within 28 days. If the target analogue is valid, the same-lag analogue is valid, and same_lag_admissions > 0, prediction = last_obs * target_admissions / same_lag_admissions. Otherwise, if the target analogue is valid, prediction = target_admissions; otherwise prediction = 0.0. Required inputs are only task.json and history.csv. Fallbacks: zero or invalid same-lag denominator uses the direct target analogue when available; missing target analogue outputs 0.0; final value must be finite and nonnegative.", "rationale": "The fixed long_lag case has a 203-day gap with last observation 2024-04-27=2337, valid target analogue 2023-11-18=3422, and valid same-lag analogue 2023-04-29=909, so a finite ratio-adjusted forecast is available and differs from the parent's direct 3422.", "title": "Long-lag ratio-adjusted annual analogue", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "gap_days=203 uses the long branch; valid 2023-11-18=3422 and 2023-04-29=909, so prediction=2337*3422/909, about 8797.8, not the parent direct 3422."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 5931.565649602005. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Short-lag blend of seasonal ratio and target analogue for weekly US influenza
hospital admissions.

Mechanism:
- Short-lag regime (gap_days <= 28):
  1. Compute last_obs_date and last_obs_admissions from the final history row.
  2. Find obs_a = closest row to (target_end_date - 364 days), valid if within 28 days.
  3. Find obs_b = closest row to (last_obs_date - 364 days), valid if within 28 days.
  4. If obs_a and obs_b are valid and obs_b_admissions > 0:
       ratio_pred = last_obs_admissions * obs_a_admissions / obs_b_admissions
     Otherwise:
       ratio_pred = last_obs_admissions
  5. If obs_a is valid and obs_a_admissions > 0:
       prediction = 0.5 * ratio_pred + 0.5 * obs_a_admissions
     Otherwise:
       prediction = ratio_pred

- Long-lag regime (gap_days > 28): Use the annual analogue directly.
    obs_c = observation closest to (target_end_date - 364 days)
    prediction = obs_c_admissions (if within 28 days, else 0.0)

Applicability: Blending the ratio-adjusted forecast with the last year's
target-week value reduces single-week ratio variance while preserving seasonal
adjustment. This is especially helpful when the current anchor or denominator
is an outlier relative to last year.

Deviation from parent: The parent uses only the ratio prediction in the
short-lag branch. This version blends 50/50 with the target analogue (obs_a)
when available, reducing variance from noisy single-week ratios.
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
    elif n == 1:
        prediction = float(history["admissions"].iloc[0])
    else:
        last_obs_date = history["date"].iloc[-1]
        last_obs_admissions = float(history["admissions"].iloc[-1])
        gap_days = (target_end_date - last_obs_date).days

        if gap_days > 28:
            # Long-lag: annual analogue
            target_last_year = target_end_date - pd.Timedelta(days=364)
            diffs = (history["date"] - target_last_year).abs()
            idx = diffs.idxmin()
            min_diff = diffs.iloc[idx]

            if min_diff <= pd.Timedelta(days=28):
                prediction = float(history["admissions"].iloc[idx])
            else:
                prediction = 0.0
        else:
            # Short-lag: blend of seasonal ratio and target analogue
            target_analogue_date = target_end_date - pd.Timedelta(days=364)
            last_obs_analogue_date = last_obs_date - pd.Timedelta(days=364)

            # Find obs_a: closest to target_analogue_date
            diffs_a = (history["date"] - target_analogue_date).abs()
            idx_a = diffs_a.idxmin()
            min_diff_a = diffs_a.iloc[idx_a]
            obs_a_valid = min_diff_a <= pd.Timedelta(days=28)
            obs_a_admissions = float(history["admissions"].iloc[idx_a])

            # Find obs_b: closest to last_obs_analogue_date
            diffs_b = (history["date"] - last_obs_analogue_date).abs()
            idx_b = diffs_b.idxmin()
            min_diff_b = diffs_b.iloc[idx_b]
            obs_b_valid = min_diff_b <= pd.Timedelta(days=28)
            obs_b_admissions = float(history["admissions"].iloc[idx_b])

            # Compute ratio prediction
            if obs_a_valid and obs_b_valid and obs_b_admissions > 0:
                ratio_pred = last_obs_admissions * obs_a_admissions / obs_b_admissions
            else:
                ratio_pred = last_obs_admissions

            # Blend with target analogue if available
            if obs_a_valid and obs_a_admissions > 0:
                prediction = 0.5 * ratio_pred + 0.5 * obs_a_admissions
            else:
                prediction = ratio_pred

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
