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

sample_id: n092. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n045-d000", "hypothesis": "With only 1–2.6 seasons of data (n=83–138, period=52), the additive trend component is poorly identified and likely captures the seasonal rise/fall rather than a true long-term trend. Removing the trend reduces overfitting and should lower MAE on the 28 short-lag origins where Holt-Winters is active.", "implementation_instructions": "1. Read ./input/task.json for target_end_date and ./input/history.csv (date, admissions), sort by date.\n2. If n == 0: prediction = 0.\n3. If n >= 104: Fit statsmodels ExponentialSmoothing(series, trend=None, seasonal='add', seasonal_periods=52, initialization_method='estimated'). Compute forecast_steps = (target_end_date - last_date).days // 7. If forecast_steps <= 0, prediction = last value. Else prediction = fitted.forecast(forecast_steps)[-1].\n4. If n < 104 or ExponentialSmoothing raises an exception: use the parent's single-week seasonal ratio fallback (S_target * last_value / S_recent, with S_recent==0 guard returning S_target).\n5. Clamp prediction to max(0, value). Write to ./working/prediction.json.\nRequired inputs: history.csv, task.json. Fallback: seasonal ratio on any exception or insufficient history.", "rationale": "The parent uses trend='add' with n ranging from 104 to 138 rows and seasonal_periods=52, meaning the trend is estimated from at most 1.6 independent seasonal cycles. Flu admissions have no meaningful secular trend; the apparent drift is the seasonal cycle itself, which the seasonal component already models.", "title": "No-trend Holt-Winters (level + seasonal only)", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2023-11-25"], "expected": "Model uses trend=None; forecast_steps=2 (last_date 2024-11-09 to target 2024-11-23); prediction is finite, nonnegative, and produced without any trend extrapolation component."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 324.2755543803684. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Holt-Winters exponential smoothing for weekly NY flu admissions forecasting.

Mechanism:
- When n >= 104 (at least 2 full seasons): Use statsmodels Holt-Winters
  (ExponentialSmoothing) with additive trend and additive seasonality
  (period=52). This learns the full 52-week seasonal profile, level, and
  trend from all available history, capturing interannual shape shifts
  that a single-point ratio cannot.
  Forecast horizon = (target_end_date - last_date).days // 7 weeks.
  prediction = max(0, forecast value at the target horizon).

- When n < 104 (insufficient for 2 full seasons): Fall back to single-week
  seasonal ratio: S_target * (last_value / S_recent), where S_target is
  the observation closest to target_end_date - 364 days and S_recent is
  the observation closest to last_date - 364 days. If S_recent == 0,
  fall back to S_target.

Fallbacks:
- Empty history: prediction = 0.
- If ExponentialSmoothing raises an exception: fall back to single-week ratio.
- Prediction clamped to >= 0.

Applicability: Most useful when the seasonal shape or peak timing shifts
year-over-year, which a single-point ratio cannot capture. The full seasonal
profile learned by Holt-Winters provides a more robust forecast when the
flu season's temporal structure changes between years.
"""

import json
import os

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def seasonal_ratio_fallback(df, target_end_date):
    """Single-week seasonal ratio fallback."""
    n = len(df)
    if n == 0:
        return 0.0

    last_date = df["date"].iloc[-1]
    last_value = float(df["admissions"].iloc[-1])

    # S_target: admissions of row closest to target_end_date - 364 days
    target_last_year = target_end_date - pd.Timedelta(days=364)
    diffs_target = (df["date"] - target_last_year).abs()
    idx_target = diffs_target.idxmin()
    S_target = float(df["admissions"].iloc[idx_target])

    # S_recent: admissions of row closest to last_date - 364 days
    recent_last_year = last_date - pd.Timedelta(days=364)
    diffs_recent = (df["date"] - recent_last_year).abs()
    idx_recent = diffs_recent.idxmin()
    S_recent = float(df["admissions"].iloc[idx_recent])

    if S_recent > 0:
        prediction = S_target * (last_value / S_recent)
    else:
        prediction = S_target

    return max(0.0, prediction)


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    elif n < 104:
        # Insufficient for 2 full seasons: use seasonal ratio fallback
        prediction = seasonal_ratio_fallback(df, target_end_date)
    else:
        # Holt-Winters path
        try:
            series = df["admissions"].astype(float).values

            # Compute forecast steps from last observation to target
            last_date = df["date"].iloc[-1]
            forecast_steps = (target_end_date - last_date).days // 7

            if forecast_steps <= 0:
                # Target is at or before last observation (safety)
                prediction = float(series[-1])
            else:
                model = ExponentialSmoothing(
                    series,
                    trend="add",
                    seasonal="add",
                    seasonal_periods=52,
                    initialization_method="estimated",
                )
                fitted = model.fit()
                forecast = fitted.forecast(forecast_steps)
                prediction = float(forecast[-1])
        except Exception:
            # Fallback to seasonal ratio
            prediction = seasonal_ratio_fallback(df, target_end_date)

    # Clamp to nonnegative
    prediction = max(0.0, float(prediction))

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
