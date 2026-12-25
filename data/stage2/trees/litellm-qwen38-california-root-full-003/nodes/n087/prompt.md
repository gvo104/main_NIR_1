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

sample_id: n087. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n042-d001", "hypothesis": "For target_lag_days > 14 or n < 104, stale origins should not return a bare last-year target value. Forecasting as recent level plus the median historical uplift from the target season to the same recent anchor week uses available stale level and calendar distance, should reduce repeated long-lag predictions, and may improve MAE when current-season intensity differs from last year.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv. Let target_end_date, dates, y, n, last_date, and target_lag_days=(target_end_date-last_date).days. If target_lag_days <= 14 and n >= 104, retain the parent HW branch: fit ExponentialSmoothing with additive damped trend, additive 52-week seasonality, and estimated initialization; forecast max(1, round(target_lag_days/7)) steps and take the last value. Otherwise: A=closest value to target_end_date-364d within 21d; recent_level=median(last up to 6 y) if n>0 else 0. Build uplifts: for each history date w with abs(w-(target_end_date-364d)) <= 21d, find c closest to w-target_lag_days within 21d; if found append y[w]-y[c]. Set U=median(uplifts) if any exist, otherwise None. If U is finite, prediction=recent_level+U; else if A is finite prediction=A; else mean(y) if n>0 else 0. If HW fails, fall back to A or mean(y). No division is used; if n==0 write 0. Clip prediction to >=0 and replace nonfinite values with mean(y) if n>0 else 0. Write ./working/prediction.json as a JSON object containing the prediction number.", "rationale": "long_lag has last available 2024-04-27=151 alongside 2023-11-18=360 and 2023-04-29=26, so the parent bare seasonal naive would ignore the current spring level relative to the prior spring.", "title": "Long-lag seasonal uplift from recent level", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "long_lag has target_lag_days=203 and n=83, so it takes the stale uplift branch; recent_level is based on 2024-04-27=151 and the uplift set includes 360-26=334 from 2023-11-18 versus 2023-04-29, so it writes a finite nonnegative uplift-adjusted forecast, not bare A=360."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 436.27131634148066. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Lag-conditional forecasting for weekly California influenza hospital admissions.

Mechanism:
- For short-lag origins (target_lag_days <= 14) with sufficient history (n >= 104):
  Fit ExponentialSmoothing (additive damped trend, additive 52-week seasonal,
  estimated initialization). Forecast target_lag_weeks steps ahead.
  Use the pure HW forecast without blending.
- For long-lag origins (target_lag_days > 14) or insufficient history (n < 104):
  Use seasonal naive (observation closest to target_end_date - 364 days,
  if within 21 days); otherwise use overall mean.

Rationale:
During rapid seasonal onset (Oct-Nov), the seasonal naive anchor (e.g., last
year's peak ~459) is much higher than the current trajectory. Blending with
seasonal naive (as in the parent) systematically over-predicts. Pure HW with
damped trend better captures the current upward trajectory for short-lag
origins. For long-lag origins where HW cannot be reliably fitted (n < 104),
seasonal naive provides a reasonable anchor.

Deviation from parent: The parent blended 0.6*HW + 0.4*seasonal_naive for all
origins where both were available. This version removes the blend for short-lag
origins, recovering pure-HW performance while preserving the seasonal naive
fallback for long-lag origins.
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

    last_date = dates[-1]
    target_lag_days = (target_end_date - last_date).days
    target_lag_weeks = max(1, round(target_lag_days / 7))

    # Compute seasonal naive anchor
    seasonal_naive = None
    target_minus_52w = target_end_date - pd.Timedelta(days=364)
    date_diffs = np.abs((dates - target_minus_52w).days).values
    idx_sn = int(np.argmin(date_diffs))
    if date_diffs[idx_sn] <= 21:
        seasonal_naive = float(y[idx_sn])

    # Decision: pure HW for short-lag with enough data, else seasonal naive/mean
    prediction = None

    if target_lag_days <= 14 and n >= 104:
        # Short-lag with sufficient history: use pure HW (no blend)
        try:
            from statsmodels.tsa.holtwinters import ExponentialSmoothing

            model = ExponentialSmoothing(
                y,
                trend="add",
                damped_trend=True,
                seasonal="add",
                seasonal_periods=52,
                initialization_method="estimated",
            )
            fitted = model.fit()
            forecast = fitted.forecast(target_lag_weeks)
            prediction = float(forecast[-1])
        except Exception:
            prediction = None

        # If HW failed, fall back to seasonal naive or mean
        if prediction is None or not np.isfinite(prediction):
            if seasonal_naive is not None:
                prediction = seasonal_naive
            else:
                prediction = float(np.mean(y))
    else:
        # Long-lag or insufficient history: seasonal naive or mean
        if seasonal_naive is not None:
            prediction = seasonal_naive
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
