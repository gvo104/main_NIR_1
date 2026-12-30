# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Texas influenza hospital admissions.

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
- 2022-10-01,129
- 2022-10-08,225
- 2022-10-15,311
- 2024-04-13,208
- 2024-04-20,190
- 2024-04-27,150

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n010. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n004-d000", "hypothesis": "When the target is within 28 days of the last observation and prior-year values exist near both the last-observation date and the target date, scaling the prior-year target value by the ratio of current to prior-year at the last-observation date captures seasonal momentum that pure persistence misses. Expected to reduce MAE on the 28 short-lag origins during building or declining seasons by incorporating the expected 2-week seasonal trajectory.", "implementation_instructions": "Read history.csv and task.json as before. Filter to date <= target_end_date. Compute target_lag_days = (target_end_date - last_date).days. If target_lag_days <= 28: (1) Compute anchor_last = last_date - 365 days. Find the row in df whose date is closest to anchor_last within 7 days; call its value py_last. (2) Compute anchor_target = target_end_date - 365 days. Find the row in df whose date is closest to anchor_target within 7 days; call its value py_target. (3) If both py_last and py_target are found and py_last > 0: prediction = py_target * (last_value / py_last). (4) Fallback: if either prior-year observation is not found within 7 days, or py_last == 0, use prediction = last_value (persistence). If target_lag_days > 28: use the same long-lag logic as the parent (nearest prior-year within 7 days of target-365, else median of last 12, else median of all). Clip to nonnegative. All arithmetic uses float division. No learned model; purely calendar-based.", "rationale": "In the short_lag case, recent values show a clear upward trend (2, 79, 46, 63, 95, 182) while the prior-year value at the target period is 534, suggesting the season is still building and pure persistence of 182 likely under-predicts the 2-week-ahead target.", "title": "Seasonal ratio scaling for short lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "Seasonal ratio branch taken: py_last=427 (2023-11-11, 2 days from anchor 2023-11-09), py_target=534 (2023-11-25, 2 days from anchor 2023-11-23), forecast = 534*(182/427) ≈ 227.5"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 529.8. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Last-value persistence for short lag, prior-year seasonal for long lag.

Mechanism:
- If the target end date is within 28 days of the latest observation,
  forecast the most recent observed admission value (persistence / last value).
  This captures the current level more accurately than a 3-week mean,
  especially during trends (surges or declines).
- If the gap exceeds 28 days, fall back to the nearest prior-year observation
  (within 7 days of target_end_date - 365), tie broken by earlier date;
  if none exists, use median of last 12 rows, or median of all rows as last resort.
- Output is clipped to be nonnegative.

Applicability: Effective when recent data is available (short lag <= 28 days).
For long lags, relies on seasonal recurrence from the prior year.

Deviation from parent: Replaced the 3-week mean in the short-lag branch with
the single last observed value, per the planner direction n001-d000.
"""

import json
import os
from datetime import datetime, timedelta

import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter to rows with date <= target_end_date (no future observations)
    df = df[df["date"] <= target_end_date].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_date).days

        if target_lag_days <= 28:
            # Main mechanism: last observed value (persistence)
            prediction = df["admissions"].iloc[-1]
        else:
            # Fallback: nearest released value to target_end_date - 365 within 7 days
            anchor_date = target_end_date - timedelta(days=365)
            distances = (df["date"] - anchor_date).abs()
            min_dist = distances.min()

            if min_dist <= timedelta(days=7):
                # Find all rows at minimum distance, tie by earlier date
                candidates = df[distances == min_dist]
                candidate = candidates.sort_values("date").iloc[0]
                prediction = candidate["admissions"]
            else:
                # Median of last 12 rows if available, else median of all rows
                n = min(12, len(df))
                prediction = df["admissions"].iloc[-n:].median()

    # Clip to nonnegative
    prediction = max(0.0, float(prediction))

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
