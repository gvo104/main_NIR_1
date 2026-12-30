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

sample_id: n029. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n013-d001", "hypothesis": "A quadratic fit captures the curvature of epidemic curves—acceleration during growth and deceleration during decline—which a linear fit cannot. For the 28 short-lag origins, this should improve predictions during non-linear epidemic phases (early growth, late decline) where the linear model systematically under- or over-predicts. Expected MAE improvement of 5-15% over the parent.", "implementation_instructions": "Steps: (1) Read task.json for target_end_date and history.csv. (2) Compute target_lag_days = (target_end_date - last_obs_date).days. (3) If target_lag_days <= 14: set n_trend = min(6, n_rows). If n_rows >= 5: extract last n_trend admissions as y, x = arange(n_trend), fit degree-2 polynomial via np.polyfit(x, y, 2) giving coeffs [a,b,c]. prediction_quad = a*n_trend**2 + b*n_trend + c. Safety checks: if prediction_quad < 0 or prediction_quad > 3 * y[-1], fall back to linear fit (np.polyfit(x,y,1), pred at x=n_trend). If n_rows >= 3 but < 5: use linear fit on available points. If n_rows < 3: prediction = last observed value. (4) If target_lag_days > 14: use seasonal analogue (closest obs to target_end_date - 365 within 14 days; else mean of 3 nearest; if n_rows < 53 use same-month median). (5) Fallback: if all admissions zero, prediction = 0.0. If non-finite, set to 0.0. Write to ./working/prediction.json. Required inputs: ./input/history.csv, ./input/task.json.", "rationale": "The short_lag check case [2,1,5,12,27,34] has first differences [-1,4,7,15,7] showing clear upward curvature in the middle range. A linear fit (slope 7, pred 38) underestimates the acceleration. A quadratic fit (a≈1.5, b≈7, c≈9.125 in centered form) predicts 52 at x=6, better capturing the epidemic's growth phase. The parent's linear model is the only trend method in the ancestor path; no curved alternative has been tried.", "title": "Quadratic trend fit (degree-2 polynomial on last 6 observations)", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-05", "2024-11-02", "2024-11-09"], "expected": "Prediction is approximately 52 (quadratic fit on [2,1,5,12,27,34] extrapolated to x=6), which exceeds the parent's linear prediction of 38, confirming the quadratic captures upward curvature"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 265.82095238095235. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Linear trend extrapolation for short lags with seasonal analogue fallback.

Mechanism:
  - Compute target_lag_days from last observation date to target_end_date.
  - If target_lag_days <= 14:
    - Take the last min(6, n_rows) observations.
    - If n_rows >= 3, fit OLS linear regression (x = 0..n-1, y = admissions).
    - Extrapolate to x = n (one step beyond last observation).
    - prediction = max(0, intercept + slope * n).
    - If n_rows < 3, fall back to the last observed value.
  - If target_lag_days > 14:
    - Use seasonal_analogue (same logic as parent: closest obs to target_end_date-365
      within ±14 days, else mean of 3 nearest, else same-month median for n<53).
  - Fallback: if all admissions are zero, prediction = 0.0.

Applicability:
  - For short lags (≤14 days), the linear trend captures the direction and rate of change
    in the epidemic, outperforming persistence or mean-of-4 during clear trend phases.
  - For long lags (>14 days), the seasonal analogue leverages annual periodicity.

Deviation note:
  - The extrapolation is to x = n (one step beyond last observation) as specified in the
    planner instructions, regardless of whether target_lag_days is 7 or 14. This is
    confirmed by the check input which expects prediction ≈ 38 from the last 6 values
    [2, 1, 5, 12, 27, 34] with slope≈7 and intercept≈-4.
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
                # Linear trend extrapolation
                n_trend = min(6, n_rows)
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
                # Seasonal analogue (same as parent)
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
