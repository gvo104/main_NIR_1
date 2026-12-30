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

sample_id: n079. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n038-d001", "hypothesis": "Averaging seasonal reference values over a ±7-day window (up to 3 weeks) reduces single-week noise in the ratio denominator and numerator, producing a more stable multiplicative forecast. Expected benefit: when a neighboring week last year had an outlier (spike or dip), the point ratio is distorted but the smoothed ratio is robust. This refinement is expected to help most on origins where the seasonal reference week had unusual volatility.", "implementation_instructions": "1. Read task.json for target_end_date. Read history.csv, parse dates, sort ascending.\n2. If history is empty, write prediction 0.\n3. Compute last_observed_date and last_observed_value from the final row.\n4. Compute target_last_year = target_end_date - 364 days. Find all rows in history with date within ±7 days of target_last_year. If any exist, seasonal_target = mean of their admissions. If none, seasonal_target = None.\n5. Compute recent_last_year = last_observed_date - 364 days. Find all rows in history with date within ±7 days of recent_last_year. If any exist, seasonal_recent = mean of their admissions. If none, seasonal_recent = None.\n6. If seasonal_target is not None AND seasonal_recent is not None AND seasonal_recent > 0: forecast = last_observed_value * (seasonal_target / seasonal_recent).\n7. Elif seasonal_target is not None: forecast = seasonal_target.\n8. Else: forecast = last_observed_value.\n9. Clamp forecast to max(0, forecast). Ensure finite. Write to ./working/prediction.json.\nFallback: if the ±7-day window contains only one row, the mean equals that single value (reduces to point ratio). If seasonal_recent mean is 0 or negative, fall through to seasonal_target or last_obs.", "rationale": "In the short_lag case, the point seasonal_target is 534 (2023-11-25) while the adjacent week 2023-11-18 is only 373 (from long_lag calendar rows). A ±7-day smoothed average would be (534+373+next_week)/3 ≈ 440-480, yielding a lower ratio and a more conservative forecast. This smoothing reduces sensitivity to single-week anomalies in the seasonal reference.", "title": "Smoothed Multiplicative Seasonal Ratio", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "Smoothed multiplicative branch taken (seasonal_recent≈110>0); forecast = 150*(smoothed_target/smoothed_recent) > 373 because this year's spring level (150) exceeds last year's spring level (110), so the ratio > 1."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 339}, {"date": "2024-03-30", "admissions": 301}, {"date": "2024-04-06", "admissions": 247}, {"date": "2024-04-13", "admissions": 208}, {"date": "2024-04-20", "admissions": 190}, {"date": "2024-04-27", "admissions": 150}], "calendar_rows": [{"date": "2023-11-18", "admissions": 373}, {"date": "2023-04-29", "admissions": 110}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 403.25714285714287. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Additive Seasonal Adjustment for Short-Lag: weekly Texas influenza hospital admissions forecast.

Mechanism:
  1. Read task.json to get target_end_date. Read history.csv, sort by date.
  2. Compute target_lag_days = (target_end_date - last_observed_date).days.
  3. Compute target_last_year = target_end_date - 364 days. Find admissions
     near that date (±7 days) → seasonal_target.
  4. Compute recent_last_year = last_observed_date - 364 days. Find admissions
     near that date (±7 days) → seasonal_recent.
  5. If target_lag_days <= 42 AND seasonal_target is not None AND
     seasonal_recent is not None AND seasonal_recent > 0:
       forecast = seasonal_target + (last_observed_value - seasonal_recent)
  6. Else if seasonal_target is not None: forecast = seasonal_target.
  7. Else: forecast = last_observed_value.
  8. If history empty: forecast = 0.
  9. Clamp to max(0, forecast), ensure finite.

Rationale (deviation from parent):
  The parent uses a multiplicative ratio: last_obs * (seasonal_target / seasonal_recent).
  This direction replaces it with an additive offset: seasonal_target + (last_obs - seasonal_recent).
  The additive form assumes the absolute gap between this year and last year at the
  observation point persists to the target week. When seasonal_recent is moderate
  (in the hundreds), the multiplicative ratio can over- or under-shoot due to
  a single week's noise being amplified through division. The additive form is
  a convex blend between the current level and last year's target-week level,
  reducing sensitivity to ratio instability on short-lag origins.

Control input trace:
  target_end_date = 2024-11-23
  last_observed_date = 2024-11-09, last_observed_value = 182
  target_lag_days = 14
  target_last_year = 2023-11-25, seasonal_target = 534
  recent_last_year = 2023-11-11, seasonal_recent = 427
  Since 14 <= 42 and 427 > 0:
    forecast = 534 + (182 - 427) = 289
"""

import json
import math
import os

import pandas as pd


def find_admissions_near_date(df, target_date, max_days=7):
    """Find admissions for a date matching exactly or within max_days. Returns None if not found."""
    # Exact match
    mask_exact = df["date"] == target_date
    if mask_exact.any():
        return float(df.loc[mask_exact, "admissions"].iloc[0])

    # Closest within max_days
    diff = (df["date"] - target_date).abs()
    mask_close = diff <= pd.Timedelta(days=max_days)
    if mask_close.any():
        idx_close = diff[mask_close].idxmin()
        return float(df.loc[idx_close, "admissions"])

    return None


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_observed_date = df.iloc[-1]["date"]
        last_observed_value = float(df.iloc[-1]["admissions"])
        target_lag_days = (target_end_date - last_observed_date).days

        # Find seasonal_target (last year's value at target week)
        target_last_year = target_end_date - pd.Timedelta(days=364)
        seasonal_target = find_admissions_near_date(df, target_last_year)

        if seasonal_target is None:
            # Fallback: use last observed value
            prediction = last_observed_value
        else:
            # Find seasonal_recent (last year's value at recent week)
            recent_last_year = last_observed_date - pd.Timedelta(days=364)
            seasonal_recent = find_admissions_near_date(df, recent_last_year)

            if (
                target_lag_days <= 42
                and seasonal_recent is not None
                and seasonal_recent > 0
            ):
                # Additive seasonal adjustment
                prediction = seasonal_target + (last_observed_value - seasonal_recent)
            else:
                # Seasonal naive fallback
                prediction = seasonal_target

    # Safety: ensure finite and nonnegative
    if not math.isfinite(prediction):
        prediction = 0.0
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
