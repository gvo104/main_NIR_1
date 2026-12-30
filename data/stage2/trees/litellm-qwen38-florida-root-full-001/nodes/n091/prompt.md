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

sample_id: n091. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n044-d001", "hypothesis": "When the last observation is a significant spike (more than 2x the median of the prior 4-5 weeks), the true next-week value is likely lower than the spike due to partial mean-reversion in flu admissions. Damping the spike toward the recent median reduces MAE on volatile weeks without affecting stable periods where the last value is representative.", "implementation_instructions": "1. Read and sort history.csv by date. 2. Read target_end_date from task.json. 3. Compute lag_days = (target_end_date - last_date).days. 4. If lag_days <= 28 (short lag): a. Take the last 5 observations before the final one (i.e., rows at positions -6 through -2). If fewer than 3 are available, fall back to persistence. b. Compute med = median of those prior values. c. If med > 0 and last_val > 2 * med: prediction = (last_val + med) / 2.0 (spike-damped). d. Else: prediction = last_val (persistence). 5. If lag_days > 28 (long lag): prediction = last_val (persistence). 6. Clamp to nonnegative finite. 7. Write to ./working/prediction.json. Fallback: if history has fewer than 4 rows, use persistence.", "rationale": "The short_lag case shows recent values 53, 17, 135, 113, 101, 347 where the last value (347) is 3.4x the median of prior weeks (101), indicating a spike. Pure persistence would forecast 347, but the surrounding context (values 17-135) suggests partial reversion is likely.", "title": "Spike-damped persistence for short lags", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"], "expected": "Spike branch triggered: last_val=347, median of prior 5 values [53,17,135,113,101] = 101, 347 > 2*101=202, so prediction = (347+101)/2 = 224."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 416.54285714285714. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Pure seasonal anchor for long lags - weekly Florida influenza hospital admissions.

Mechanism:
  1. Read and sort history.csv by date.
  2. Read target_end_date from task.json.
  3. Compute lag_days = (target_end_date - last_date).days.
  4. If lag_days <= 28: prediction = last_val (latest observation, persistence).
  5. Otherwise (long lag):
     a. Find the row closest to (target_end_date - 364d) within 35 days,
        breaking ties by earliest date.
     b. If found, prediction = that row's admissions value (pure seasonal anchor).
     c. If not found, prediction = last_val (persistence fallback).
  6. Clamp to nonnegative finite.

Rationale: The parent's additive offset (D) computed from the last observation's
previous-year counterpart is unreliable across seasonal boundaries (e.g., an April
observation used to adjust a November target). Removing the offset and forecasting
only the previous-year same-date value should reduce MAE on the 7 long-lag origins
where the parent regresses relative to persistence.

Control trace (issue_date=2024-11-06, target_end_date=2024-11-16):
  - last_date = 2024-04-27, last_val = 266
  - lag_days = 203 > 28 -> long lag branch
  - seasonal_date = 2024-11-16 - 364d = 2023-11-18 -> T = 652
  - prediction = 652 (no offset applied)
"""

import json
import os
import pandas as pd
import numpy as np


def find_closest_row(df, target_date, max_days=35):
    """Find the row in df closest to target_date within max_days.
    Ties broken by earliest date (idxmin on sorted frame returns first minimum).
    Returns the admissions value as float, or None if no row within max_days."""
    if len(df) == 0:
        return None
    date_diffs = (df["date"] - target_date).abs()
    idx = date_diffs.idxmin()
    min_gap = date_diffs.min()
    if min_gap <= pd.Timedelta(days=max_days):
        return float(df.loc[idx, "admissions"])
    return None


def main():
    # Read inputs
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open("./input/task.json") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0}, f)
        return

    last_date = df.iloc[-1]["date"]
    last_val = float(df.iloc[-1]["admissions"])

    lag_days = (target_end_date - last_date).days

    if lag_days <= 28:
        prediction = last_val
    else:
        # Find seasonal anchor: closest row to (target_end_date - 364d) within 35 days
        seasonal_date = target_end_date - pd.Timedelta(days=364)
        seasonal_val = find_closest_row(df, seasonal_date, max_days=35)
        if seasonal_val is not None:
            prediction = seasonal_val
        else:
            prediction = last_val

    # Ensure finite and nonnegative
    prediction = float(prediction)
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
