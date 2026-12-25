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

sample_id: n071. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n034-d001", "hypothesis": "For long-lag origins (gap > 28 days), the target falls in the next flu season's peak. The prior-year value at the target date is the best available signal for the expected level. The parent's ratio scaling (last_value / B) is unreliable because it compares the current season's end-of-season value to last year's same-date value, producing extreme ratios (e.g., 2.57 in the fixed case) that inflate the forecast. Using A directly avoids this distortion. Expected effect: reduces MAE on the 7 long-lag origins.", "implementation_instructions": "For gap_days > 28: (1) target_last_year = target_end_date - 364 days. (2) Find the history row with date closest to target_last_year; call it A_date and A. (3) a_dist = |A_date - target_last_year|.days. (4) If a_dist <= 21: prediction = A. (5) If a_dist > 21: prediction = last_value (persistence fallback, prior-year data too sparse). (6) Clamp to >= 0. For gap_days <= 28 (short-lag): keep the parent's gated seasonal anchor unchanged. Required inputs: history.csv (date, admissions), task.json (target_end_date). Fallback: if no history rows exist (n=0), prediction = 0. If n < 3, prediction = last_value.", "rationale": "In the long_lag fixed case, the last observation is 2337 (2024-04-27, end of flu season declining from 5911). The prior-year value at the target date is 3422 (2023-11-18). The parent computes ratio = 2337/909 = 2.57 and predicts 3422*2.57 = 8795, which is implausibly high for a November peak. The prior-year level 3422 is a more reasonable estimate of next November's peak.", "title": "Prior-year level without ratio scaling for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2024-04-20", "2024-04-13"], "expected": "Prediction equals 3422 (the prior-year value at the target date, from calendar row 2023-11-18), not the parent's ratio-inflated 8795."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6381.675123256543. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Ratio-confidence gated seasonal anchor for weekly US influenza hospital admissions.

Mechanism:
- Short-lag regime (gap_days <= 28): Gated seasonal anchor.
  (1) target_analogue_date = target_end_date - 364 days
  (2) comparable_date = last_obs_date - 364 days
  (3) A = admissions at history date closest to target_analogue_date
  (4) B = admissions at history date closest to comparable_date
  (5) a_dist = |A_date - target_analogue_date|.days; b_dist = |B_date - comparable_date|.days
  (6) If a_dist > 21 or b_dist > 21: prediction = last_value (persistence fallback)
  (7) If B <= 0 or not finite: prediction = last_value
  (8) ratio = last_value / B
      If 0.7 <= ratio <= 1.3: prediction = A * clip(ratio, 0.3, 3.0)
      Else: prediction = last_value
  (9) If A <= 0 or not finite: prediction = last_value
  (10) Clamp to >= 0

- Long-lag regime (gap_days > 28): Seasonal ratio scaling (unchanged from parent).
  (1) A = admission closest to target_end_date - 364 days
  (2) B = admission closest to last_obs_date - 364 days
  (3) If B > 0: prediction = A * (last_value / B)
  (4) If B == 0: prediction = A
  (5) Clamp to non-negative

Key deviation from parent (n016): The short-lag branch now gates the seasonal anchor
on ratio confidence. The parent used a wide distance threshold (84 days) and a wide
ratio clip [0.5, 2.0] without checking whether the current/prior-year ratio was
reasonably close to 1. This caused the anchor to amplify noise when seasons differed
in intensity. The new gate (distance <= 21 days AND ratio in [0.7, 1.3]) ensures the
anchor only activates when the prior-year analogue is both temporally close and
seasonally comparable, falling back to persistence otherwise.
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
            # Short-lag: Ratio-confidence gated seasonal anchor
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

            # Check if closest dates are within 21 days of their anchors
            a_dist = abs((A_date - target_analogue_date).days)
            b_dist = abs((B_date - comparable_date).days)

            if a_dist > 21 or b_dist > 21:
                # Persistence fallback: analogue dates too far away
                prediction = last_obs_value
            elif B <= 0 or not np.isfinite(B):
                # Cannot compute meaningful ratio
                prediction = last_obs_value
            else:
                ratio = last_obs_value / B
                if 0.7 <= ratio <= 1.3:
                    # Ratio is confident: use seasonal anchor
                    if A > 0 and np.isfinite(A):
                        ratio_clipped = float(np.clip(ratio, 0.3, 3.0))
                        prediction = A * ratio_clipped
                    else:
                        prediction = last_obs_value
                else:
                    # Ratio too extreme: seasons not comparable, use persistence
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
