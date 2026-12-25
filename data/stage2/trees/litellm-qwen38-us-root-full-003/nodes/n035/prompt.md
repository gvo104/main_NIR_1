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

sample_id: n035. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n016-d001", "hypothesis": "At 161–203 day lead times the single-point ratio (last_value / B) is high-variance because one week's admissions can be an outlier within the seasonal tail. Replacing it with the median of weekly ratios over the last min(8, n) weeks (each compared to its 364-day-prior counterpart) reduces ratio variance and stabilizes the long-lag forecast.", "implementation_instructions": "Modify only the long-lag branch (gap_days > 28). Keep the short-lag branch unchanged from the parent.\n\nLong-lag logic:\n1. Compute target_analogue_date = target_end_date - 364 days.\n2. Find A = admissions at history date closest to target_analogue_date. If A <= 0 or not finite: prediction = last_value.\n3. Determine the window: W = min(8, n). For each of the last W rows (index n-W through n-1):\n   a. Let d_i = history.date.iloc[i], v_i = history.admissions.iloc[i].\n   b. Find the history row whose date is closest to d_i - 364 days. Let its value be p_i and distance dist_i.\n   c. If p_i > 0 and dist_i <= 21: record ratio_i = v_i / p_i.\n4. If at least 3 valid ratios exist: median_ratio = median of collected ratios. prediction = A * median_ratio.\n5. Else if exactly 1 or 2 valid ratios exist: use their mean as the ratio. prediction = A * mean_ratio.\n6. Else (0 valid ratios): prediction = A (if A > 0 and finite), else last_value.\n7. Clamp prediction to >= 0.\n\nRequired inputs: history.csv, task.json. No new dependencies.\nFallback: if n == 0, prediction = 0.0. If n < 3, prediction = last_value.", "rationale": "The long-lag branch (7 origins) uses a single B value to form the ratio. In the fixed long_lag input the last observation (2024-04-27, 2337) sits at the tail of a declining season (5911→2337 over 6 weeks), so a single-week ratio of 2337/909 ≈ 2.57 may overstate the season-to-season intensity shift. A median over multiple weeks smooths this.", "title": "Multi-week median ratio for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2024-04-20", "2024-04-13"], "expected": "At least 3 valid weekly ratios are computed (each recent week matched to its 364-day-prior counterpart within 21 days). The median ratio is used, and prediction = 3422 * median_ratio. Since the recent weeks show a consistent declining tail with a single-point ratio of 2337/909 ≈ 2.57, the median should be in the range [1.5, 3.5], yielding a prediction in [5133, 12000]."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6858.803088129362. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Short-lag seasonal-anchor forecast for weekly US influenza hospital admissions.

Mechanism:
- Short-lag regime (target within 28 days of last observation): Seasonal anchor
  using calendar-aligned prior-year values:
  (1) target_analogue_date = target_end_date - 364 days
  (2) comparable_date = last_obs_date - 364 days
  (3) A = admission at history date closest to target_analogue_date
  (4) B = admission at history date closest to comparable_date
  (5) If closest A or B date is more than 84 days from its anchor, fallback to last_value
  (6) If B > 0: ratio = last_value / B, clip to [0.5, 2.0], prediction = A * ratio
  (7) If B == 0: prediction = A (if positive and finite), else last_value
  (8) If A not positive/finite: prediction = last_value

- Long-lag regime (target > 28 days from last observation): Seasonal ratio scaling
  (unchanged from parent):
  (1) A = admission closest to target_end_date - 364 days
  (2) B = admission closest to last_obs_date - 364 days
  (3) If B > 0: prediction = A * (last_value / B)
  (4) If B == 0: prediction = A
  (5) Clamp to non-negative

Deviation from parent: The short-lag branch is replaced from OLS linear trend
extrapolation to a seasonal anchor approach that uses calendar-aligned prior-year
observations. The long-lag branch is preserved unchanged from the parent.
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
            # Long-lag: Seasonal ratio scaling (unchanged from parent)
            target_last_year = target_end_date - pd.Timedelta(days=364)
            diffs_a = (history["date"] - target_last_year).abs()
            idx_a = diffs_a.idxmin()
            A = float(history["admissions"].iloc[idx_a])

            last_obs_last_year = last_obs_date - pd.Timedelta(days=364)
            diffs_b = (history["date"] - last_obs_last_year).abs()
            idx_b = diffs_b.idxmin()
            B = float(history["admissions"].iloc[idx_b])

            if B > 0:
                ratio = last_obs_value / B
                prediction = A * ratio
            else:
                prediction = A

            prediction = max(0.0, prediction)
        else:
            # Short-lag: Seasonal anchor
            target_analogue_date = target_end_date - pd.Timedelta(days=364)
            comparable_date = last_obs_date - pd.Timedelta(days=364)

            # Find A: closest to target_analogue_date
            diffs_a = (history["date"] - target_analogue_date).abs()
            idx_a = diffs_a.idxmin()
            A_date = history["date"].iloc[idx_a]
            A = float(history["admissions"].iloc[idx_a])

            # Find B: closest to comparable_date
            diffs_b = (history["date"] - comparable_date).abs()
            idx_b = diffs_b.idxmin()
            B_date = history["date"].iloc[idx_b]
            B = float(history["admissions"].iloc[idx_b])

            # Check if closest dates are within 84 days of their anchors
            a_dist = abs((A_date - target_analogue_date).days)
            b_dist = abs((B_date - comparable_date).days)

            if a_dist > 84 or b_dist > 84:
                prediction = last_obs_value
            else:
                if B > 0 and np.isfinite(B):
                    ratio = last_obs_value / B
                    ratio = float(np.clip(ratio, 0.5, 2.0))
                    if A > 0 and np.isfinite(A):
                        prediction = A * ratio
                    else:
                        prediction = last_obs_value
                else:
                    if A > 0 and np.isfinite(A):
                        prediction = A
                    else:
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
