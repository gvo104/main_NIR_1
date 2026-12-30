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

sample_id: n050. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n024-d000", "hypothesis": "During active flu season (recent level > 20), the damped trend underestimates the target because it extrapolates a linear slope that lags behind the seasonal peak. Blending the trend forecast with the one-year-ago observation at 50/50 captures both the current trajectory and the expected seasonal magnitude, reducing MAE on the 28 short-lag origins that fall in or near flu season.", "implementation_instructions": "Read task.json and history.csv as in the parent. Compute target_lag_days. If target_lag_days <= 28: (1) Compute the damped trend forecast exactly as the parent (last min(6,n) points, polyfit slope, 0.85 damping, steps_ahead = lag/7, clamp to 0). (2) Compute seasonal_naive: find the observation in history whose date is closest to target_end_date - 365 days. If found within 21 days, use its value; otherwise set seasonal_naive = None. (3) If last_observation_value > 20 AND seasonal_naive is not None: prediction = 0.5 * trend_forecast + 0.5 * seasonal_naive. (4) Else: prediction = trend_forecast (or persistence if n < 3). Fallback: if history is empty, prediction = 0. If target_lag_days > 28, use the parent's multi-year seasonal average unchanged. Ensure prediction is finite and nonnegative.", "rationale": "In the short_lag fixed input, the last 6 values are [2,1,5,12,27,34] showing rapid seasonal ramp-up. The parent's damped trend gives ~46, while the calendar row 2023-11-25 shows 102 admissions at the same time last year. The true value is likely between these, suggesting the trend alone is too conservative during the growth phase.", "title": "Blend damped trend with seasonal naive for active-season short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2023-11-25"], "expected": "Last obs (2024-11-09) has value 34 > 20, so the blend branch is taken. Seasonal naive finds 2023-11-25 (value 102) within 21 days of target_end_date-365=2023-11-23. Prediction = 0.5*trend + 0.5*102, which exceeds the parent's pure trend forecast of ~46."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 260.11402040816324. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Damped trend extrapolation for short-lag origins and multi-year seasonal
average for long-lag origins in weekly Illinois influenza hospital admissions
forecasting.

Mechanism:
  - Compute target_lag_days = (target_end_date - last_observation_date).days.
  - If target_lag_days <= 28: damped linear trend extrapolation.
    (1) Take the last min(6, n) observations from history.
    (2) If n < 3, fall back to persistence (last value).
    (3) Fit a simple linear regression with x = week index (0, 1, 2, ...)
        and y = admissions.
    (4) Compute slope from the regression.
    (5) steps_ahead = (target_end_date - last_obs_date).days / 7.
    (6) prediction = last_value + 0.85 * slope * steps_ahead.
    (7) Clamp to max(0, prediction).
    Rationale: during flu season growth or decline phases, a damped linear
    trend captures directional movement better than persistence.
  - If target_lag_days > 28: multi-year seasonal average.
    For k in {1, 2, 3}: compute anchor = target_end_date - k*365 days.
    Find all observations within ±14 days of each anchor and collect their
    values. Prediction = mean of all collected values across all years.
  - Fallback (no observations found within any ±14-day window): median of
    observations in the same calendar month ±1.
  - If history is empty: prediction = 0.

Applicability:
  - Short-lag origins (lag ≤ 28 days): damped trend captures the current
    trajectory (rising or falling) during active flu seasons.
  - Long-lag origins (lag > 28 days): multi-year seasonal average leverages
    annual periodicity with reduced variance from averaging across years.

Deviation note:
  - The 0.85 damping factor prevents over-extrapolation when the trend is
    steep or noisy, which is important for weekly influenza data where
    trends can reverse quickly.
  - With weekly data and a ±14-day window, typically 3-4 observations per
    year are captured for the seasonal average. Averaging across all years
    and all qualifying observations provides a robust local seasonal estimate.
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
        last_obs_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_obs_date).days

        if target_lag_days <= 28:
            # Damped linear trend extrapolation
            if n_rows < 3:
                # Fallback: persistence
                prediction = float(df["admissions"].iloc[-1])
            else:
                # Take last min(6, n) observations
                window_size = min(6, n_rows)
                recent = df.iloc[-window_size:].reset_index(drop=True)
                y = recent["admissions"].values.astype(float)
                x = np.arange(window_size, dtype=float)

                # Fit linear regression: y = intercept + slope * x
                slope, intercept = np.polyfit(x, y, 1)

                # steps_ahead in weeks
                steps_ahead = (target_end_date - last_obs_date).days / 7.0

                # Damped trend extrapolation
                last_value = y[-1]
                prediction = last_value + 0.85 * slope * steps_ahead

                # Clamp to nonnegative
                prediction = max(0.0, prediction)
        else:
            # Long-lag: multi-year seasonal average
            collected_values = []
            for k in range(1, 4):  # k = 1, 2, 3 years back
                anchor = target_end_date - pd.Timedelta(days=k * 365)
                date_diffs = (df["date"] - anchor).abs()
                mask = date_diffs <= pd.Timedelta(days=14)
                if mask.sum() > 0:
                    collected_values.extend(df.loc[mask, "admissions"].tolist())

            if len(collected_values) > 0:
                prediction = float(np.mean(collected_values))
            else:
                # Fallback: median of observations in same calendar month ±1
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
