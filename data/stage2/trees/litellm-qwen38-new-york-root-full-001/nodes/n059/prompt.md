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

sample_id: n059. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n028-d001", "hypothesis": "For gap > 28 days, using the last-year same-calendar value directly should reduce repeated stale-level predictions and reduce MAE relative to the parent's geometric mean, especially for the 7 long-lag origins where the latest observation is 5-6 months old.", "implementation_instructions": "Read task.json for target_end_date and issue_date and history.csv. Filter history to date <= issue_date, sort by date, and if empty or the last admissions value is nonfinite write 0. Let last_date and last_val be the final row. gap = target_end_date - last_date. If gap <= 28 days, keep the parent short branch pred = last_val. If gap > 28 days: t_ly = target_end_date - 364 days. Select the closest history row to t_ly, with tie broken by earlier date. If no row exists or the closest row is more than 28 days from t_ly, fall back to pred = last_val. Let seasonal_val be that row's admissions. If seasonal_val is finite and > 0, set pred = seasonal_val; otherwise set pred = last_val. Clamp to a finite value >= 0 and write prediction.", "rationale": "Ancestor n001 with persistence plus seasonal-naive fallback scored 349.74, better than n005/n028 at 356.90, indicating the long-lag geometric blend is not helping; long_lag shows a stale last value 163 on 2024-04-27 and a last-year target candidate 123 on 2023-11-18.", "title": "Long-lag seasonal target with missing-value guard", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18"], "expected": "gap 203 > 28, long branch; closest to 2023-11-16 is 2023-11-18 with value 123, so prediction=123.0 rather than the parent's sqrt(123*163)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 356.9035169013593. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Restore short-lag persistence: use last observation for gap <= 28 days.

Mechanism:
  - If the gap between the last observed date and target_end_date is <= 28 days:
      prediction = float(admissions.iloc[-1])  (the most recent released week)
  - If the gap > 28 days (long-lag branch, unchanged from parent n013):
      a. Compute target_last_year = target_end_date - 364 days.
      b. Find the observation whose date is closest to target_last_year; call its value seasonal_val.
      c. Let last_val = last observed admissions value.
      d. If seasonal_val > 0 and last_val > 0: prediction = sqrt(seasonal_val * last_val).
      e. If one is zero: prediction = max(seasonal_val, last_val).
      f. If both zero: prediction = 0.
  - Clamp to max(0.0, prediction).

Rationale:
  The parent (n013) used the mean of the last two observations in the short-lag branch,
  which dilutes the most recent level signal. The direction n013-d000 hypothesizes that
  the most recent released week is the strongest level signal for short gaps. Replacing
  the two-week average with the last observation restores responsiveness on the 28
  short-lag origins. The control check confirms: gap = 14 days, prediction = 55.0.

Control check (sample n028):
  - target_end_date = 2024-11-23, last_date = 2024-11-09, gap = 14 days <= 28
  - prediction = float(55) = 55.0
"""

import json
import os
import math
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback: empty history
    if len(df) == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_val = float(df["admissions"].iloc[-1])

        gap_days = (target_end_date - last_date).days

        if gap_days <= 28:
            # Short-lag branch: use the last observation directly
            prediction = last_val
        else:
            # Long-lag branch: geometric-mean seasonal blend (unchanged from parent)
            target_last_year = target_end_date - pd.Timedelta(days=364)
            diffs = (df["date"] - target_last_year).abs()
            idx = diffs.idxmin()
            seasonal_val = float(df["admissions"].iloc[idx])

            if seasonal_val > 0 and last_val > 0:
                prediction = math.sqrt(seasonal_val * last_val)
            elif seasonal_val > 0 or last_val > 0:
                prediction = max(seasonal_val, last_val)
            else:
                prediction = 0.0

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
