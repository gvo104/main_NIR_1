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

sample_id: n072. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n035-d000", "hypothesis": "The seasonal anchor (n016, MAE 6859) underperforms persistence (n000, MAE 6333) on the 28 short-lag origins, indicating the prior-year ratio adds noise. A damped linear trend on the last 4 weeks captures recent momentum without external seasonal information, reducing variance while tracking the current trajectory. Expected to beat both persistence and the seasonal anchor on short-lag origins.", "implementation_instructions": "Replace the short-lag branch (gap_days <= 28) with: (1) W = min(4, n); take the last W rows. (2) If W < 3: prediction = last_value. (3) Otherwise: assign x = [0, 1, ..., W-1], y = last W admissions values. Fit OLS: slope = Sxy/Sxx, intercept = mean_y - slope*mean_x. (4) x_target = (target_end_date - last_obs_date).days / 7 (expected ≈ 2 for 14-day gap). (5) prediction = intercept + 0.5 * slope * x_target. (6) Clamp to >= 0. Fallback: if Sxx == 0 (all same value), prediction = last_value. Required inputs: history.csv (date, admissions), task.json (target_end_date). No new dependencies.", "rationale": "The persistence baseline (n000, MAE 6332.71) outperforms all seasonal methods, and the seasonal anchor (n016, MAE 6858.80) is worse than persistence, showing that calendar-aligned ratio scaling introduces more error than signal in the short-lag regime.", "title": "Short-lag damped trend (last 4 weeks, slope × 0.5)", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"], "expected": "Using last 4 weeks (548, 1070, 1440, 2516), OLS slope ≈ 627, damped prediction at x=5 ≈ 2021, which is below the last observed value 2516 and above the 4-week mean 1394."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 7486.230623575394. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Multi-week median ratio for long-lag forecasting of weekly US influenza hospital admissions.

Mechanism:
- Short-lag regime (target within 28 days of last observation): Seasonal anchor
  using calendar-aligned prior-year values (unchanged from parent).

- Long-lag regime (target > 28 days from last observation): Multi-week median ratio
  (1) target_analogue_date = target_end_date - 364 days
  (2) A = admissions at history date closest to target_analogue_date
  (3) If A <= 0 or not finite: prediction = last_value
  (4) W = min(8, n). For each of the last W rows (index n-W through n-1):
      a. d_i = history.date.iloc[i], v_i = history.admissions.iloc[i]
      b. Find the history row whose date is closest to d_i - 364 days.
         Let its value be p_i and distance dist_i (in days).
      c. If p_i > 0 and dist_i <= 21: record ratio_i = v_i / p_i
  (5) If >= 3 valid ratios: prediction = A * median(ratios)
  (6) If 1-2 valid ratios: prediction = A * mean(ratios)
  (7) If 0 valid ratios: prediction = A (if A > 0 and finite), else last_value
  (8) Clamp prediction to >= 0

Rationale: At 161-203 day lead times, the single-point ratio (last_value / B) is
high-variance because one week's admissions can be an outlier within the seasonal
tail. Replacing it with the median of weekly ratios over the last min(8, n) weeks
(each compared to its 364-day-prior counterpart) reduces ratio variance and
stabilizes the long-lag forecast.

No new dependencies beyond the parent. All calendar alignment uses actual dates.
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
            # Long-lag: Multi-week median ratio
            target_analogue_date = target_end_date - pd.Timedelta(days=364)
            diffs_a = (history["date"] - target_analogue_date).abs()
            idx_a = diffs_a.idxmin()
            A = float(history["admissions"].iloc[idx_a])

            if not np.isfinite(A) or A <= 0:
                prediction = last_obs_value
            else:
                W = min(8, n)
                ratios = []
                for i in range(n - W, n):
                    d_i = history["date"].iloc[i]
                    v_i = float(history["admissions"].iloc[i])
                    target_prior = d_i - pd.Timedelta(days=364)
                    diffs_prior = (history["date"] - target_prior).abs()
                    idx_prior = diffs_prior.idxmin()
                    p_i = float(history["admissions"].iloc[idx_prior])
                    dist_i = abs((history["date"].iloc[idx_prior] - target_prior).days)

                    if p_i > 0 and np.isfinite(p_i) and dist_i <= 21:
                        ratios.append(v_i / p_i)

                if len(ratios) >= 3:
                    median_ratio = float(np.median(ratios))
                    prediction = A * median_ratio
                elif len(ratios) >= 1:
                    mean_ratio = float(np.mean(ratios))
                    prediction = A * mean_ratio
                else:
                    prediction = A

            prediction = max(0.0, prediction)
        else:
            # Short-lag: Seasonal anchor (unchanged from parent)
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
