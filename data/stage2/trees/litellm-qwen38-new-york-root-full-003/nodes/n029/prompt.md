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

sample_id: n029. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n013-d001", "hypothesis": "Using a single point from last year introduces variance from week-to-week random fluctuation. Averaging all available weeks within a ±21-day window of target-364, weighted by exponential decay of distance, reduces this variance while staying within the same season. Expected benefit: slightly lower MAE on long-lag origins where multiple weeks are available in the reference window, with no harm when only one week exists.", "implementation_instructions": "Read task.json and history.csv as in the parent. Compute lag_days. If lag_days > 28 (long-lag): (1) Compute ref = target_end_date - 364 days. (2) Select all rows in history with |date - ref| <= 21 days. (3) If no rows found: forecast = median of all admissions (parent fallback). (4) If exactly one row: forecast = that row's admissions (parent behavior). (5) If multiple rows: compute weights w_i = exp(-|date_i - ref| / 7) for each row. forecast = sum(w_i * admissions_i) / sum(w_i). If lag_days <= 28: use parent's persistence (last row). Clip to nonnegative, ensure finite. Write to ./working/prediction.json.", "rationale": "In the long_lag fixed input, the reference date is 2023-11-18 (123 admissions). The parent uses this single point. If additional weeks (e.g., 2023-11-11 or 2023-11-25) exist in the history, a weighted average would smooth the estimate. When only one week is available (as in this case), the result equals the parent's, confirming the fallback is safe.", "title": "Weighted multi-week seasonal reference for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "Only 2023-11-18 (123) falls within ±21 days of ref=2023-11-18; 2023-04-29 is ~233 days away and excluded. With a single qualifying row, the weighted average equals 123, matching the parent's output."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 349.74285714285713. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Single-year seasonal reference for long-lag forecasting of NY influenza hospital admissions.

Mechanism:
- For short-lag origins (lag_days <= 28): forecast = last row's admissions (persistence).
- For long-lag origins (lag_days > 28): compute ref = target_end_date - 364 days.
  Find the row in history whose date is closest to ref within ±14 days.
  If found, forecast = that row's admissions value.
  If not found, fall back to the overall median of all admissions in history.

Applicability: For long-lag origins where the most recent observation is far from
the target date, the same-calendar-week value from the most recent year is the
best available proxy for the current season's seasonal pattern. Averaging across
multiple years dilutes the signal because epidemic intensity shifts year to year
and older seasons carry different structural characteristics that bias the mean.

Deviation from parent: The parent averages across multiple years (k=1,2,3,...).
This simplifies to a single k=1 lookup, which avoids dilution with less-relevant
older seasons that may have different structural characteristics.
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
        # Long lag: single-year seasonal reference (k=1)
        ref = target_end_date - pd.Timedelta(days=364)

        # Find closest date within ±14 days
        date_diffs = (df["date"] - ref).abs()
        mask = date_diffs <= pd.Timedelta(days=14)

        if mask.any():
            idx = date_diffs[mask].idxmin()
            forecast = float(df.loc[idx, "admissions"])
        else:
            # Fallback: overall median
            forecast = float(df["admissions"].median())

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
