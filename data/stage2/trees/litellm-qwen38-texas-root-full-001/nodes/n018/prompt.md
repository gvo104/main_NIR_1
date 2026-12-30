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

sample_id: n018. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n008-d000", "hypothesis": "Scaling the last observed value by the year-over-year seasonal ratio (target_last_year / recent_last_year) captures both the current season's intensity and the expected seasonal shape. For short-lag origins where the recent observation is 2 weeks before target, this should reduce bias when this year's flu intensity differs from last year's. Expected MAE improvement primarily on the 28 short-lag origins.", "implementation_instructions": "1. Read task.json to get target_end_date. Read history.csv, sort by date. 2. Compute target_last_year = target_end_date - 364 days. Find its admissions (exact match or closest within ±7 days). Call this seasonal_target. 3. Compute recent_last_year = last_observed_date - 364 days. Find its admissions (exact match or closest within ±7 days). Call this seasonal_recent. 4. Compute target_lag_days = (target_end_date - last_observed_date).days. 5. If target_lag_days <= 42 AND seasonal_recent > 0: forecast = last_observed_value * (seasonal_target / seasonal_recent). 6. Else: forecast = seasonal_target (seasonal naive fallback). 7. If seasonal_target not found, fall back to last_observed_value. If history empty, forecast = 0. 8. Clamp to max(0, forecast), ensure finite.", "rationale": "The parent (seasonal naive, MAE 470.77) uses only last year's same-week value, ignoring that this year's overall level may differ. In the short_lag case, last year's November ramp went 427→534 (ratio 1.25), but this year's recent level is 182 (much lower than last year's 427 at the same relative point), suggesting a lighter season. The ratio approach scales 182 by 1.25 to get ~228, which is more plausible than blindly using 534.", "title": "Multiplicative Seasonal Ratio", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "target_lag=14≤42, seasonal_target=534, seasonal_recent=427, last_obs=182; forecast=182*(534/427)≈227.6, in range [200,260]"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 470.77142857142854. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal Naive (52-week lookup) forecast for weekly Texas influenza hospital admissions.

Mechanism:
  1. Compute target_last_year = target_end_date - 364 days (exactly 52 weeks, same day-of-week).
  2. Find the row in history whose date equals target_last_year. Use its admissions value.
  3. Fallback: if no exact match, find the closest row within ±7 days of target_last_year.
  4. Fallback: if no row within ±7 days, use the last observed admissions value.
  5. Fallback: if history is empty, forecast = 0.
  6. Clamp to max(0, forecast) and ensure finite.

Rationale:
  The parent (two-point linear trend, MAE 568.34) extrapolates a recent slope forward.
  For long-lag origins (161-203 days), the last observations are from spring with a
  declining slope, which is directionally wrong for November targets. The seasonal
  naive directly uses the actual value from the same calendar week last year,
  capturing the seasonal level without spurious trend extrapolation.

Control input trace:
  target_end_date = 2024-11-23
  target_last_year = 2024-11-23 - 364 days = 2023-11-25
  History contains row 2023-11-25 with admissions=534
  Forecast = 534.0
"""

import json
import math
import os

import pandas as pd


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
        # Compute the date exactly 52 weeks before target_end_date
        target_last_year = target_end_date - pd.Timedelta(days=364)

        # Step 1: Exact match
        mask_exact = df["date"] == target_last_year
        if mask_exact.any():
            prediction = float(df.loc[mask_exact, "admissions"].iloc[0])
        else:
            # Step 2: Closest within ±7 days
            diff = (df["date"] - target_last_year).abs()
            mask_close = diff <= pd.Timedelta(days=7)
            if mask_close.any():
                # Find the closest one
                idx_close = diff[mask_close].idxmin()
                prediction = float(df.loc[idx_close, "admissions"])
            else:
                # Step 3: Use last observation
                prediction = float(df.iloc[-1]["admissions"])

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
