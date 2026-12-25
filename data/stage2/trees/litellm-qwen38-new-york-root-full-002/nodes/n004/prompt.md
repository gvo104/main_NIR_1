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

sample_id: n004. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n001-d000", "hypothesis": "The persistence baseline (MAE 370.46) outperforms the annual analogue (MAE 532.71) because 28 of 35 origins have only 14-day lag where the last observed value is a strong predictor. On the 7 long-lag origins (161-203 days), the annual analogue should dominate. A hard switch at lag=60 days selects the best method per regime, reducing overall MAE below both individual baselines.", "implementation_instructions": "1. Read task.json to get target_end_date. Read history.csv, sort by date.\n2. Compute lag_days = (target_end_date - last_observed_date).days.\n3. If lag_days <= 60: forecast = last observed admissions value (persistence).\n4. If lag_days > 60: compute target_minus_1yr = target_end_date - 364 days. Find the observation closest to target_minus_1yr within ±14 days; if none, expand to ±28 days; if none, use median of observations in the same calendar month of the previous year; if none, median of same calendar month any year; if none, median of all observations.\n5. Clamp forecast to max(0, value). Write to ./working/prediction.json.\nFallback: if history is empty (should not occur per spec), write 0.0.", "rationale": "The parent (annual analogue, MAE 532.71) is worse than the persistence ancestor (MAE 370.46), indicating the analogue hurts on the 28 short-lag origins where recent data is fresh. The lag distribution has a clean gap between 14 and 161 days, making a threshold switch unambiguous.", "title": "Lag-adaptive switch: persistence vs annual analogue", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "prediction equals 55.0 (last observed value on 2024-11-09, since target_lag_days=14 which is <= 60, so persistence branch is taken)"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 532.7142857142857. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Annual Analogue (Same Calendar Week Last Year) forecaster for weekly NY influenza admissions.

Mechanism: The value at the same calendar week in the previous year (target_end_date - 364 days,
preserving Saturday alignment) captures seasonal timing and magnitude. This is the primary signal
for long-lag origins where recent data is stale, and a strong baseline for short-lag origins.

Fallback hierarchy:
1. Closest observation within ±14 days of (target_end_date - 364d)
2. Closest observation within ±28 days of (target_end_date - 364d)
3. Median of observations in the same calendar month of the previous year
4. Median of observations in the same calendar month (any year)
5. Median of all available observations
"""

import json
import os
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.to_datetime(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Compute the same-week-last-year date (364 days = 52 weeks, preserves weekday)
    target_minus_1yr = target_end_date - pd.Timedelta(days=364)

    # Compute absolute date differences
    date_diff = (df["date"] - target_minus_1yr).abs()

    forecast = None

    # Step 1: closest within ±14 days
    mask_14 = date_diff <= pd.Timedelta(days=14)
    if mask_14.any():
        candidates = df[mask_14].copy()
        candidates["diff"] = (candidates["date"] - target_minus_1yr).abs()
        closest = candidates.loc[candidates["diff"].idxmin()]
        forecast = float(closest["admissions"])

    # Step 2: closest within ±28 days
    if forecast is None:
        mask_28 = date_diff <= pd.Timedelta(days=28)
        if mask_28.any():
            candidates = df[mask_28].copy()
            candidates["diff"] = (candidates["date"] - target_minus_1yr).abs()
            closest = candidates.loc[candidates["diff"].idxmin()]
            forecast = float(closest["admissions"])

    # Step 3: median of same calendar month in the previous year
    if forecast is None:
        target_month = target_end_date.month
        prev_year = target_end_date.year - 1
        mask_month_prev = (df["date"].dt.month == target_month) & (
            df["date"].dt.year == prev_year
        )
        if mask_month_prev.any():
            forecast = float(df.loc[mask_month_prev, "admissions"].median())

    # Step 4: median of same calendar month (any year)
    if forecast is None:
        mask_month = df["date"].dt.month == target_month
        if mask_month.any():
            forecast = float(df.loc[mask_month, "admissions"].median())

    # Step 5: median of all observations
    if forecast is None:
        forecast = float(df["admissions"].median())

    # Ensure nonnegative and finite
    forecast = max(0.0, float(forecast))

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
