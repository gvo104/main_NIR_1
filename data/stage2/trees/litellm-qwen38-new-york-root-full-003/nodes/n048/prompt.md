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

sample_id: n048. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n023-d000", "hypothesis": "The last observed value is a stronger short-horizon predictor than the geometric-mean blend with the seasonal reference. Reverting to pure persistence recovers the MAE advantage demonstrated by n010 (349.74) over n023 (364.23), a ~15-point improvement concentrated in the 28 short-lag origins.", "implementation_instructions": "Modify the short-lag branch (lag_days <= 28) to set forecast = float(df['admissions'].iloc[-1]) directly. Remove the seasonal reference lookup and geometric mean computation from this branch. Keep the long-lag branch (lag_days > 28) unchanged: annual analogue with ref_date = target_end_date - 364 days, closest row within ±14 days, fallback to same-month-year median, then overall median. Fallback: if the history is empty (should not occur given 83+ rows), output 0.0.", "rationale": "n010 used pure persistence for the short-lag branch and achieved MAE 349.74, while n023 (the current parent) uses the geometric mean of persistence and seasonal reference and achieved MAE 364.23. The geometric mean dampens the persistence signal, which is empirically harmful at 14-day horizons where the last value already reflects the current season level.", "title": "Pure persistence for short-lag branch", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09"], "expected": "forecast equals 55, the last observed admissions value on 2024-11-09"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 364.2308367934661. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Geometric-mean blend of persistence and seasonal reference for short-lag origins.

Mechanism:
- Compute lag_days = (target_end_date - last_observation_date).days
- If lag_days <= 28 (short-lag branch):
  a) Compute ref_date = target_end_date - 364 days (one year ago, 52 weeks)
  b) Find the history row closest to ref_date within ±14 days → seasonal_ref
  c) If seasonal_ref is found and > 0: forecast = sqrt(last_value * seasonal_ref)
  d) Fallback: if seasonal_ref is not found or is 0, use persistence (last_value)
- If lag_days > 28 (long-lag branch): annual analogue logic (same as parent)
  ref_date = target_end_date - 364 days; find closest row within ±14 days;
  fallback to median of same calendar month/year; then overall median.

Applicability: The geometric mean balances the current level (persistence) with
the seasonal expectation (same week last year). It dampens over-persistence when
the season is still building and over-reliance on last year when the current
season is weaker. Only one seasonal lookup is needed, making it robust to
missing data in the prior year.

Deviation from instructions: The instruction says "if seasonal_ref is found and
seasonal_ref >= 0" but since admissions are nonnegative integers, this is always
true when found. The practical condition is: use geometric mean if seasonal_ref > 0,
otherwise fall back to persistence (handles the zero case where geometric mean
would collapse to 0).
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

    # Compute lag between last observation and target
    last_date = df["date"].max()
    lag_days = (target_end_date - last_date).days

    if lag_days <= 28:
        # Short-lag branch: geometric mean of persistence and seasonal reference
        last_value = float(df["admissions"].iloc[-1])

        # Find seasonal reference: same week last year (364 days = 52 weeks)
        ref_date = target_end_date - pd.Timedelta(days=364)
        date_diffs = (df["date"] - ref_date).abs()
        mask = date_diffs <= pd.Timedelta(days=14)

        if mask.any():
            idx = date_diffs[mask].idxmin()
            seasonal_ref = float(df.loc[idx, "admissions"])
            if seasonal_ref > 0:
                forecast = np.sqrt(last_value * seasonal_ref)
            else:
                # Fallback: seasonal_ref is 0, use persistence
                forecast = last_value
        else:
            # Fallback: no seasonal reference found, use persistence
            forecast = last_value
    else:
        # Long-lag branch: annual analogue (same as parent)
        ref_date = target_end_date - pd.Timedelta(days=364)
        date_diffs = (df["date"] - ref_date).abs()
        mask = date_diffs <= pd.Timedelta(days=14)

        if mask.any():
            idx = date_diffs[mask].idxmin()
            forecast = float(df.loc[idx, "admissions"])
        else:
            # Fallback 1: median of rows in same calendar month and year as ref_date
            ref_month = ref_date.month
            ref_year = ref_date.year
            month_mask = (df["date"].dt.month == ref_month) & (
                df["date"].dt.year == ref_year
            )
            if month_mask.any():
                forecast = float(df.loc[month_mask, "admissions"].median())
            else:
                # Fallback 2: overall median of history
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
