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

sample_id: n060. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n029-d000", "hypothesis": "Pooling all observations within ±14 days of target_end_date − 365k (for every k ≥ 1 that falls in history) and averaging them reduces variance compared to the parent's single nearest-observation analogue. Expected benefit: more stable long-lag forecasts, especially when a single year's value is an outlier. Applies to the 7 long-lag origins (lag 161–203 days).", "implementation_instructions": "1. Read history.csv and task.json as in the parent. 2. Compute target_lag_days. If > 14 (long-lag branch): 3. For k = 1, 2, 3, …: compute anchor_k = target_end_date − 365*k. Collect all observations whose date falls within [anchor_k − 14 days, anchor_k + 14 days]. Stop when anchor_k is before the first date in history. 4. If the pooled set is non-empty: prediction = mean of pooled admissions. 5. Fallback: if pooled set is empty (no observations in any year's window), use same-month median of all history (as parent does for n<53). 6. If all admissions are zero, prediction = 0. 7. Ensure finite and nonnegative. No new inputs required beyond history.csv and task.json already used by the parent.", "rationale": "The parent uses the single closest observation to target−365 (or mean of 3 nearest if >14 days away). For the long_lag case, this yields 72 from 2023-11-18 alone, discarding the 2022-November observations also present in the 83-row history. Pooling across years uses all available seasonal information.", "title": "Multi-year seasonal pool for long lags", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27"], "expected": "The pool includes 2023-11-18 (72) from k=1 and at least one 2022-November observation from k=2, so the forecast is the mean of ≥2 values from different years, differing from the parent's single-value 72."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 216}, {"date": "2024-03-30", "admissions": 204}, {"date": "2024-04-06", "admissions": 182}, {"date": "2024-04-13", "admissions": 186}, {"date": "2024-04-20", "admissions": 122}, {"date": "2024-04-27", "admissions": 86}], "calendar_rows": [{"date": "2023-11-18", "admissions": 72}, {"date": "2023-04-29", "admissions": 19}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 257.4714285714289. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Quadratic trend extrapolation for short lags with seasonal analogue fallback.

Mechanism:
  - Compute target_lag_days from last observation date to target_end_date.
  - If target_lag_days <= 14:
    - Take the last min(6, n_rows) observations.
    - If n_rows >= 5: fit degree-2 polynomial (np.polyfit with deg=2) on x=arange(n_trend).
      Extrapolate to x = n_trend (one step beyond last observation).
      Safety: if prediction < 0 or prediction > 3 * y[-1], fall back to linear fit.
    - If n_rows >= 3 but < 5: fit linear (degree-1) polynomial, extrapolate to x = n_trend.
    - If n_rows < 3: prediction = last observed value.
  - If target_lag_days > 14:
    - Use seasonal analogue (closest obs to target_end_date-365 within ±14 days,
      else mean of 3 nearest, else same-month median for n<53).
  - Fallback: if all admissions are zero, prediction = 0.0. If non-finite, set to 0.0.

Applicability:
  - The quadratic captures curvature in epidemic curves (acceleration during growth,
    deceleration during decline) that a linear fit cannot.
  - For the check case [2,1,5,12,27,34], the quadratic predicts 52 vs linear's 38,
    better capturing the upward acceleration of the epidemic.

Deviation note:
  - The safety check (prediction > 3 * y[-1]) prevents the quadratic from overshooting
    in cases where curvature is negative (declining epidemic) and the quadratic would
    predict an unreasonably large value. In such cases, the linear fallback is used.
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
                # Trend extrapolation
                n_trend = min(6, n_rows)
                if n_rows >= 5:
                    y = df["admissions"].iloc[-n_trend:].values.astype(float)
                    x = np.arange(n_trend, dtype=float)
                    # Fit quadratic: y = a*x^2 + b*x + c
                    coeffs = np.polyfit(x, y, 2)
                    prediction_quad = (
                        coeffs[0] * n_trend**2 + coeffs[1] * n_trend + coeffs[2]
                    )

                    # Safety checks
                    if prediction_quad < 0 or prediction_quad > 3 * y[-1]:
                        # Fall back to linear
                        slope, intercept = np.polyfit(x, y, 1)
                        prediction = intercept + slope * n_trend
                        prediction = max(0.0, prediction)
                    else:
                        prediction = prediction_quad
                elif n_rows >= 3:
                    y = df["admissions"].iloc[-n_trend:].values.astype(float)
                    x = np.arange(n_trend, dtype=float)
                    slope, intercept = np.polyfit(x, y, 1)
                    prediction = intercept + slope * n_trend
                    prediction = max(0.0, prediction)
                else:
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
