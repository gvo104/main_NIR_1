# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly California influenza hospital admissions.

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
- 2022-10-01,68
- 2022-10-08,92
- 2022-10-15,87
- 2024-04-13,178
- 2024-04-20,154
- 2024-04-27,151

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n078. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n038-d000", "hypothesis": "For 14-day-lag origins, fit additive trend and 52-week seasonality to all weekly admissions available before the issue date. Expected effect: lower MAE than raw persistence when the final week is noisy inside a trending seasonal rise, while staying close to the recent level if the series is flat.", "implementation_instructions": "Replace only the target_lag_days <= 28 branch. Parse task.json and history.csv; filter date <= issue_date; sort by date. If no rows, write 0. Let h = max(1, int(np.ceil((target_end_date - last_date).days / 7))). If n >= 53, fit statsmodels.tsa.holtwinters.ExponentialSmoothing with endog=admissions, trend='add', seasonal='add', seasonal_periods=52, initialization_method='estimated'; take the last value of model.fit().forecast(h), clip to >=0. If n < 53, use persistence. If fitting raises or result is nonfinite, fallback to persistence y[-1]. Keep the parent's long-lag seasonal-naive branch unchanged. Required inputs are ./input/history.csv and ./input/task.json; no future rows are used, and the 52-week seasonal period matches the weekly calendar. Deterministic; no zero denominators are introduced.", "rationale": "short_lag contains 2024-11-09=142, 2024-10-26=130, and prior-year seasonal rows 2023-11-25=459 and 2023-11-11=231, so the parent's last-observation-only branch discards usable seasonal and trend information.", "title": "Short-lag additive seasonal ETS", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2024-10-26"], "expected": "lag=14, so the short ETS branch is taken; it uses 2024-11-09=142 and seasonal information near 2023-11-25=459 to forecast 2 weekly steps, producing a finite nonnegative value rather than n008's raw persistence branch."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 516.0285714285715. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Lag-adaptive forecasting for weekly California influenza hospital admissions.

Mechanism:
- Compute target_lag_days = (target_end_date - last_observed_date).days
- If target_lag_days <= 28: forecast = y[-1] (the last observation, i.e. persistence).
  Rationale: flu admissions exhibit trending behavior (rising/falling season)
  where the most recent observation best captures the current direction.
  Averaging dilutes this signal and worsens MAE (n008 scored 516.03 vs n018's 781.01).
- If target_lag_days > 28: forecast = admissions from the row whose date is
  closest to target_end_date - 364 days (seasonal naive / same-week-last-year).
  Rationale: for long-lag origins the last observation is stale; the annual
  cycle provides the strongest available signal without trend extrapolation.
- Fallback for long-lag case: if the closest row is more than 14 days from
  target_minus_52w (seasonal gap), use the mean of observations from the same
  calendar month in the prior year; if that set is empty, use the overall mean.
- Forecast is clipped to nonnegative and checked for finiteness.

Applicability: Designed for the observed validation regime where 28 origins
have ~14-day lag (persistence captures the current trend level) and 7
origins have 161-203 day lag (seasonal naive captures the annual cycle).

Deviation from parent: Replaces the 4-week mean with last-observation
persistence for the short-lag branch, based on empirical evidence that
trending behavior makes the most recent value a better 14-day-ahead predictor.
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

    dates = pd.DatetimeIndex(df["date"].values)
    y = df["admissions"].values.astype(float)
    n = len(df)

    last_observed_date = dates[-1]
    target_lag_days = (target_end_date - last_observed_date).days

    if target_lag_days <= 28:
        # Short lag: persistence (last observation)
        prediction = float(y[-1])
    else:
        # Long lag: seasonal naive (same week last year)
        target_minus_52w = target_end_date - pd.Timedelta(days=364)
        date_diffs = np.abs((dates - target_minus_52w).days).values
        idx = int(np.argmin(date_diffs))

        if date_diffs[idx] <= 14:
            prediction = float(y[idx])
        else:
            # Fallback: mean of same calendar month in the prior year
            target_month = target_end_date.month
            target_year = target_end_date.year
            mask = (df["date"].dt.month == target_month) & (
                df["date"].dt.year == target_year - 1
            )
            if mask.any():
                prediction = float(y[mask.values].mean())
            else:
                prediction = float(np.mean(y))

    # Clip to nonnegative
    prediction = max(0.0, prediction)

    # Safety: ensure finite
    if not np.isfinite(prediction):
        prediction = float(np.mean(y))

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
