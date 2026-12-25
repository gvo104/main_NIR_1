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

sample_id: n060. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n029-d000", "hypothesis": "The ±21-day window with exponential weighting (parent) introduces noise from adjacent weeks whose values reflect different epidemic phases. The single closest row to target−364 (n013 behavior) was more accurate (MAE 349.74 vs 351.15). Reverting to single-point should reduce error on the 7 long-lag origins by avoiding dilution from neighboring weeks.", "implementation_instructions": "Read task.json and history.csv as in parent. Compute lag_days = (target_end_date − last_date).days. If lag_days ≤ 28: forecast = last row admissions (persistence, unchanged). If lag_days > 28: compute ref = target_end_date − 364 days. Find the row in history whose date is closest to ref (minimum |date − ref|). If no row exists within 28 days of ref, fallback to median of all admissions. Otherwise forecast = that row's admissions value. Clip to ≥ 0, ensure finite. Write to ./working/prediction.json.", "rationale": "n013 (single-point, k=1) scored MAE 349.74 while n029 (±21-day weighted window) scored 351.15, a 1.4 MAE regression attributable to the 7 long-lag origins where the expanded window pulls the forecast toward adjacent-week values.", "title": "Single-point seasonal lookup for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18"], "expected": "forecast equals 123, the admissions value at 2023-11-18 which is exactly target_end_date(2024-11-16) − 364 days"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 351.1543020931908. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Weighted multi-week seasonal reference for long-lag forecasting of NY influenza hospital admissions.

Mechanism:
- For short-lag origins (lag_days <= 28): forecast = last row's admissions (persistence).
- For long-lag origins (lag_days > 28):
  1. Compute ref = target_end_date - 364 days (same calendar week last year).
  2. Select all rows in history with |date - ref| <= 21 days.
  3. If no rows found: forecast = median of all admissions (fallback).
  4. If exactly one row: forecast = that row's admissions (matches parent behavior).
  5. If multiple rows: compute weights w_i = exp(-|date_i - ref| / 7) for each row.
     forecast = sum(w_i * admissions_i) / sum(w_i).

Applicability: For long-lag origins where the most recent observation is far from
the target date, the same-calendar-week value from the most recent year is the
best available proxy. Averaging all available weeks within a ±21-day window of
the reference date, weighted by exponential decay of distance, reduces variance
from week-to-week random fluctuation while staying within the same season.
When only one week is available (as in the control case), the result equals
the parent's single-point lookup, confirming the fallback is safe.

Deviation from parent: The parent selects only the single closest row within
±14 days. This direction expands the window to ±21 days and uses exponential
decay weighting when multiple qualifying rows exist, reducing variance without
introducing bias from distant weeks.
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

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Compute lag in days
    lag_days = (target_end_date - df["date"].max()).days

    if lag_days <= 28:
        # Short lag: persistence (last row's admissions)
        forecast = float(df["admissions"].iloc[-1])
    else:
        # Long lag: weighted multi-week seasonal reference
        ref = target_end_date - pd.Timedelta(days=364)

        # Select all rows within ±21 days of ref
        date_diffs = (df["date"] - ref).abs()
        mask = date_diffs <= pd.Timedelta(days=21)
        selected = df[mask]

        if len(selected) == 0:
            # Fallback: overall median
            forecast = float(df["admissions"].median())
        elif len(selected) == 1:
            # Single row: use its value directly (matches parent behavior)
            forecast = float(selected["admissions"].iloc[0])
        else:
            # Multiple rows: exponential decay weighted average
            distances = (selected["date"] - ref).abs().dt.total_seconds() / 86400.0
            weights = np.exp(-distances / 7.0)
            forecast = float(
                np.sum(weights * selected["admissions"].values) / np.sum(weights)
            )

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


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
