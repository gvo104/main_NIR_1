# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly California influenza hospital admissions.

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
- 2022-10-01,68
- 2022-10-08,92
- 2022-10-15,87
- 2024-04-13,178
- 2024-04-20,154
- 2024-04-27,151

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n055. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n026-d001", "hypothesis": "For gap <= 28, pure persistence ignores the historical change from the last-observation week to the target week, so forecasts can repeat the last value and miss seasonal turns. Adding a small clipped correction from the prior-year change between last_obs_date and target_end_date should improve short-lag MAE during rising/falling winter weeks while retaining the fresh last observation as the main level.", "implementation_instructions": "Read task.json and history.csv, filter date <= issue_date, sort. If empty, prediction=0. gap=(target_end_date-last_obs_date).days. If gap >28, keep parent long-lag branch. If gap <=28: base=last admissions. target_cand=target_end_date-364d; last_cand=last_obs_date-364d. For each candidate choose the nearest history date within 14 days, ties to earlier date; if none, within 28 days; if none, fallback to base. If both found, delta=target_value-last_value. adjustment=0.25*delta. cap=0.25*base if base>0 else 5.0; clip adjustment to [-cap,cap]. prediction=base+adjustment. If any value is NaN, skip correction and use base. Clamp finite nonnegative. Zero/missing fallback: missing prior-year candidate, empty history, or nonfinite result uses parent persistence or 0 if base is nonfinite.", "rationale": "short_lag shows 2024-11-09=142 and released prior-year 2023-11-11=231 to 2023-11-25=459, a positive seasonal transition parent discards; ancestor n012 shows recent smoothing hurts, so the base remains persistence.", "title": "Short-lag persistence plus prior-year transition correction", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "gap 14 takes short branch; the 364-day prior-year target date is 2023-11-25=459 and the 364-day prior-year last-observation date is 2023-11-11=231, delta=228, clipped adjustment +35.5, prediction 177.5."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 516.0457142857142. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Revert short-lag to persistence.

Mechanism:
1. Read history.csv and task.json.
2. Compute gap_days = (target_end_date - last_obs_date).days.
3. If gap_days <= 28: prediction = last observation value (pure persistence).
   The rationale is that on short-lag origins (28 of 35 total), the last
   observation is at most 28 days stale and already reflects the current
   trajectory. Smoothing with older weeks (as in the 4-week EWA parent)
   biases the forecast toward different seasonal levels and adds error.
4. If gap_days > 28: use prior-year seasonal signal.
   - cand = target_end_date - 364 days
   - Find all observations within ±14 days of cand; take their mean.
   - If none within ±14, widen to ±28 days.
   - If still none, use overall median of all observations.
5. Fallback for empty history: prediction = 0.
6. Clamp to [0, inf). Write {"prediction": value} to ./working/prediction.json.

Applicability:
- Short-lag origins (gap <= 28 days): persistence is optimal because the
  last observation is fresh and the EWA's weight on older weeks pulls the
  estimate away from the most current level during volatile seasonal
  transitions. Ancestor n000 (pure persistence, MAE 525.77) outperformed
  n012 (4-week EWA, MAE 642.47) by 117 points overall.
- Long-lag origins (gap > 28 days): recent data is stale, so we rely on
  the prior-year seasonal signal via a ±14-day window mean.

Deviation from parent: The parent uses an exponentially weighted average of
the last 4 observations for short-lag origins. This version reverts to pure
persistence (last observation only) for short-lag origins, as directed by
the planner hypothesis.

Check trace:
- target_end_date = 2024-11-23, last_obs_date = 2024-11-09
- gap_days = 14 <= 28, so short-lag branch is taken
- prediction = 142 (the last observation value)
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read and sort history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        gap_days = (target_end_date - last_obs_date).days

        if gap_days <= 28:
            # Short-lag: pure persistence (last observation)
            prediction = float(df["admissions"].iloc[-1])
        else:
            # Long-lag: prior-year window mean
            cand = target_end_date - pd.Timedelta(days=364)
            diff = (df["date"] - cand).abs()

            # Primary: mean of all observations within ±14 days of cand
            mask_14 = diff <= pd.Timedelta(days=14)
            if mask_14.any():
                prediction = float(df.loc[mask_14, "admissions"].mean())
            else:
                # Fallback 1: widen to ±28 days
                mask_28 = diff <= pd.Timedelta(days=28)
                if mask_28.any():
                    prediction = float(df.loc[mask_28, "admissions"].mean())
                else:
                    # Fallback 2: overall median
                    prediction = float(df["admissions"].median())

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
