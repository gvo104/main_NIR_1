# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly US influenza hospital admissions.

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
- 2022-10-01,891
- 2022-10-08,1276
- 2022-10-15,1618
- 2024-04-13,3957
- 2024-04-20,2860
- 2024-04-27,2337

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n030. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n014-d000", "hypothesis": "During the autumn rise and spring fall phases, admissions change week-over-week in a seasonally predictable pattern. Pure persistence ignores this change. Scaling the last observation by the ratio of last year's target-week value to last year's same-offset value captures the typical seasonal acceleration or deceleration, reducing MAE on the 28 short-lag origins where the target is 1-2 weeks ahead.", "implementation_instructions": "Read history.csv and task.json as before. Compute lag_days = (target_end_date - last_obs_date).days. If lag_days <= 28: compute seasonal_last_date = last_obs_date - 364 days, seasonal_target_date = target_end_date - 364 days. Find the observation in history closest to seasonal_last_date (within 21 days); call its value v1. Find the observation closest to seasonal_target_date (within 21 days); call its value v2. If v1 > 0 and v2 is found: ratio = v2 / v1; prediction = last_obs_value * ratio. Fallbacks: if v1 is not found or v1 == 0, use persistence (last_obs_value). If v2 is not found, use persistence. If ratio > 5 or ratio < 0.2, clip to [0.2, 5] to avoid extreme extrapolation. If lag_days > 28: use the parent's seasonal naive logic unchanged (nearest obs to target_end_date - 364 within 28 days, then month-mean fallback, then overall mean). Ensure prediction is finite and nonnegative.", "rationale": "In the short_lag case, admissions rose from 2776 (2023-11-11) to 4387 (2023-11-25) last year, a ratio of 1.58. The parent's pure persistence predicts 2516 for 2024-11-23, but the seasonal pattern suggests the value should be higher (~3975). The 28 short-lag origins (14-day lag) dominate the score at 80% of origins.", "title": "Seasonal ratio adjustment for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "Short-lag branch taken (lag=14). Seasonal ratio = 4387/2776 ≈ 1.58. Prediction ≈ 2516 × 1.58 ≈ 3975, which is greater than the parent's persistence value of 2516."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6235.571428571428. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Lag-aware hybrid: persistence for short-lag, seasonal naive for long-lag.

Mechanism:
- Compute lag_days = (target_end_date - last_obs_date).days
- If lag_days <= 28: use persistence (last observed admissions value).
  This captures current level and momentum for origins where recent data
  is available.
- If lag_days > 28: use seasonal naive (observation closest to
  target_end_date - 364 days within ±28 days). This anchors to the
  correct seasonal level when the last observation is from a different
  flu season.

Fallback hierarchy for the seasonal branch:
1. Nearest observation within ±14 days of seasonal date
2. Nearest observation within ±28 days of seasonal date
3. Mean of observations in same calendar month ± 1 month as target_end_date
4. Overall mean of all admissions
5. If history is empty, prediction = 0

Applicability: For origins where the last observation is within 28 days
of target_end_date (28 of 35 validation origins), persistence captures
the current level and momentum far better than a 52-week-prior value.
For origins where the last observation is 161+ days prior (7 of 35 origins),
the 52-week-prior value anchors to the correct seasonal level.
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

    # Handle empty history
    if df.empty:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        last_obs_value = float(df["admissions"].iloc[-1])
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28:
            # Persistence: use last observed value
            prediction = last_obs_value
        else:
            # Seasonal naive: find observation closest to target_end_date - 364 days
            seasonal_date = target_end_date - pd.Timedelta(days=364)
            date_diff = (df["date"] - seasonal_date).abs()

            # Try ±14 days first
            within_14 = date_diff <= pd.Timedelta(days=14)
            if within_14.any():
                candidates = df[within_14]
                min_diff = (candidates["date"] - seasonal_date).abs().min()
                closest = candidates[
                    (candidates["date"] - seasonal_date).abs() == min_diff
                ]
                prediction = float(closest["admissions"].iloc[0])
            else:
                # Try ±28 days
                within_28 = date_diff <= pd.Timedelta(days=28)
                if within_28.any():
                    candidates = df[within_28]
                    min_diff = (candidates["date"] - seasonal_date).abs().min()
                    closest = candidates[
                        (candidates["date"] - seasonal_date).abs() == min_diff
                    ]
                    prediction = float(closest["admissions"].iloc[0])
                else:
                    # Fallback: mean of observations in same month ± 1 month
                    target_month = target_end_date.month
                    valid_months = set()
                    for dm in [-1, 0, 1]:
                        m = (target_month - 1 + dm) % 12 + 1
                        valid_months.add(m)

                    month_mask = df["date"].dt.month.isin(valid_months)
                    if month_mask.any():
                        prediction = float(df.loc[month_mask, "admissions"].mean())
                    else:
                        # Overall mean
                        prediction = float(df["admissions"].mean())

    # Ensure finite and nonnegative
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
