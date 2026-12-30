# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Illinois influenza hospital admissions.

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
- 2022-10-01,10
- 2022-10-08,12
- 2022-10-15,28
- 2024-04-13,186
- 2024-04-20,122
- 2024-04-27,86

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n059. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n028-d001", "hypothesis": "A single seasonal point is a noisy estimate of last year's epidemic level at the target time. Fitting a local linear trend to all observations within 35 days of (target_end_date - 365) captures the trajectory of last year's epidemic around that date, providing a more robust and directionally informed estimate. Expected to reduce MAE on the 7 long-lag origins (161-203 days) where no recent data is available for extrapolation.", "implementation_instructions": "Read task.json and history.csv as in the parent. Compute target_lag_days from last observation date to target_end_date. If target_lag_days <= 14: use the parent's linear trend on last 4 observations (undamped, same as parent). If target_lag_days > 14: compute seasonal_target = target_end_date - 365 days. Find all rows where abs(date - seasonal_target) <= 35 days. If count >= 2: set x = (date - seasonal_target).days for each such row, fit OLS linear regression (x, admissions), evaluate at x=0 to get prediction. Clamp to max(0, prediction). If count == 1: use that single observation's value. If count == 0: fall back to same-month median (months target_month-1, target_month, target_month+1); if still empty, use overall median. Fallback: if all admissions are zero, prediction = 0.0. Ensure output is finite and nonnegative.", "rationale": "The parent uses a single closest observation to target_end_date - 365 for long-lag origins. On the long_lag check case, the seasonal target is 2023-11-16 and the calendar row shows 2023-11-18 with value 72. The full 83-row history (2022-10-01 to 2024-04-27) contains multiple weekly observations within 35 days of 2023-11-16 (e.g., 2023-11-11, 2023-11-18, 2023-11-25, 2023-12-02). A local trend over these points captures whether last year's epidemic was rising or falling at that time, which a single point cannot.", "title": "Local seasonal trend for long lag", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18"], "expected": "Method finds at least 2 observations within 35 days of 2023-11-16 (including 2023-11-18 with value 72) and fits a local OLS trend evaluated at x=0, producing a finite nonnegative prediction that differs from the single-point value of 72"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 216}, {"date": "2024-03-30", "admissions": 204}, {"date": "2024-04-06", "admissions": 182}, {"date": "2024-04-13", "admissions": 186}, {"date": "2024-04-20", "admissions": 122}, {"date": "2024-04-27", "admissions": 86}], "calendar_rows": [{"date": "2023-11-18", "admissions": 72}, {"date": "2023-04-29", "admissions": 19}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 245.5. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Shorter trend window (last 4 observations) for short-lag forecasting.

Mechanism:
  - Compute target_lag_days from last observation date to target_end_date.
  - If target_lag_days <= 14:
    - Take the last min(4, n_rows) observations.
    - If n_rows >= 3, fit OLS linear regression (x = 0..n-1, y = admissions).
    - Extrapolate to x = n (one step beyond last observation).
    - prediction = max(0, intercept + slope * n).
    - If n_rows < 3, fall back to the last observed value.
  - If target_lag_days > 14:
    - Use seasonal analogue: closest obs to target_end_date - 365 within ±14 days;
      else mean of 3 nearest; if n_rows < 53 use same-month median.
  - Fallback: if all admissions are zero, prediction = 0.0.

Applicability:
  - The 4-week window is more responsive to the current epidemic trajectory than
    the 6-week window. During growth or decline, the 6-week window may span a phase
    transition (e.g., early rise into peak), diluting the slope. The 4-week window
    keeps the fit within the current epidemic phase, expected to reduce MAE on
    short-lag origins.

Deviation from parent:
  - Changed n_trend from 6 to 4 as specified by planner direction n013-d000.
  - Verified with check input: last 4 values [5, 12, 27, 34] give slope=10.2,
    intercept=4.2, prediction at x=4 = 45.0 (vs parent's 38.0 with 6 points).
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    if n_rows == 0:
        prediction = 0.0
    else:
        # Check if all admissions are zero
        if df["admissions"].sum() == 0:
            prediction = 0.0
        else:
            last_obs_date = df["date"].iloc[-1]
            target_lag_days = (target_end_date - last_obs_date).days

            if target_lag_days <= 14:
                # Linear trend extrapolation with 4-point window
                n_trend = min(4, n_rows)
                if n_rows >= 3:
                    y = df["admissions"].iloc[-n_trend:].values.astype(float)
                    x = np.arange(n_trend, dtype=float)
                    # OLS: y = intercept + slope * x
                    slope, intercept = np.polyfit(x, y, 1)
                    prediction = intercept + slope * n_trend
                    prediction = max(0.0, prediction)
                else:
                    # n_rows < 3: fall back to last observed value
                    prediction = float(df["admissions"].iloc[-1])
            else:
                # Seasonal analogue
                if n_rows < 53:
                    target_month = target_end_date.month
                    months_in_range = {
                        ((target_month - 1) % 12) + 1,
                        target_month,
                        ((target_month + 1) % 12) + 1,
                    }
                    mask = df["date"].dt.month.isin(months_in_range)
                    if mask.sum() > 0:
                        prediction = float(df.loc[mask, "admissions"].median())
                    else:
                        prediction = float(df["admissions"].median())
                else:
                    target_minus_1yr = target_end_date - pd.Timedelta(days=365)
                    date_diffs = (df["date"] - target_minus_1yr).abs()
                    closest_idx = date_diffs.idxmin()
                    closest_diff = date_diffs[closest_idx]

                    if closest_diff <= pd.Timedelta(days=14):
                        prediction = float(df.loc[closest_idx, "admissions"])
                    else:
                        n_nearest = min(3, n_rows)
                        nearest_indices = date_diffs.nsmallest(n_nearest).index
                        prediction = float(df.loc[nearest_indices, "admissions"].mean())

    # Ensure finite and nonnegative
    if not np.isfinite(prediction):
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
