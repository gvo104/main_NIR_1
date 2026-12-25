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

sample_id: n054. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n026-d000", "hypothesis": "At the 28 short-lag origins, the 14-day gap may move admissions away from the last released week. Scaling the closest prior-year target value by the current week's ratio to its prior-year same-week value uses seasonal shape and current intensity, should reduce MAE when the current season is not on last year's exact scale, and produces origin-specific forecasts rather than repeated pure persistence.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv; parse dates, sort by date. If history is empty, write 0. Set target_end_date, last_date, last_val, and gap_days = target_end_date - last_date. For gap_days <= 28: find the closest history date to target_end_date - 364 days (T) and to last_date - 364 days (C); if equidistant choose the earlier date. If T exists and C value is finite and C > 0, ratio = T / C, clamp ratio to [0.25, 4.0], prediction = last_val * ratio. If C is missing, zero, or nonfinite, fallback prediction = last_val. For gap_days > 28, retain the parent long branch: prediction is the admissions value closest to target_end_date - 364 days, with fallback to last_val if no such observation exists. Clamp to max(0.0, prediction) and write finite JSON.", "rationale": "The parent short branch discards prior-year two-week shape and uses only the last value. The fixed short_lag case supplies the required released rows: last 2024-11-09=55, closest prior-year same-week 2023-11-11=88, and target-364 2023-11-25=178. Ancestor n005's absolute last-value blend was worse than n001, so this uses a relative YoY shape ratio instead of adding last-level directly.", "title": "Short-lag seasonal proportionality", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "short branch (gap 14); with T=178 and C=88, ratio=178/88, prediction=55*178/88=111.25."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 349.74285714285713. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Single-week seasonal anchor for long-lag forecasting of weekly NY influenza admissions.

Mechanism:
  - If the gap between the last observed date and target_end_date is <= 28 days,
    use the last observed value (persistence).
  - If the gap > 28 days (long-lag branch):
      a. Compute anchor = target_end_date - 364 days.
      b. Find the single observation in history whose date is closest to anchor.
      c. prediction = that observation's admissions value.
      d. Fallback if history is empty (should not occur with 83+ rows):
         prediction = last_val.
  - Clamp to max(0, prediction).

Rationale:
  The parent (n012, 3-week window average, MAE 350.37) regressed versus the
  single-week seasonal anchor (n001, MAE 349.74) because adjacent weeks in the
  flu season are in different phases and add noise to the anchor. Reverting to
  the single closest observation to the anchor should recover ~0.6 MAE on the
  7 long-lag origins.

Control check (sample n026):
  - target_end_date = 2024-11-16, last_date = 2024-04-27, gap = 203 days > 28
  - anchor = 2024-11-16 - 364 = 2023-11-18
  - 2023-11-18 has value 123 (from calendar_rows)
  - prediction = 123.0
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

    if len(df) == 0:
        # Fallback for empty history (should not occur)
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_val = float(df["admissions"].iloc[-1])

        gap_days = (target_end_date - last_date).days

        if gap_days <= 28:
            # Persistence: last observed value is the best single estimate
            prediction = last_val
        else:
            # Long-lag branch: single closest observation to seasonal anchor
            anchor = target_end_date - pd.Timedelta(days=364)

            diffs = (df["date"] - anchor).abs()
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
