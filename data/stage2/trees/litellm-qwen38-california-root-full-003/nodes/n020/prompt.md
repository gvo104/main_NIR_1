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

sample_id: n020. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n009-d000", "hypothesis": "For short-lag origins (14 days), the damped-trend HW model under-predicts during rapid seasonal onset because the damping factor attenuates the trend. Blending with the seasonal naive (last year same week) anchors the forecast to the previous year's peak magnitude, reducing under-prediction when the current season is tracking at or above last year's level.", "implementation_instructions": "1. Read history.csv and task.json as in parent. Compute target_lag_weeks. 2. If n >= 104: fit ExponentialSmoothing (trend='add', damped_trend=True, seasonal='add', seasonal_periods=52, initialization_method='estimated'). Get hw_forecast = fitted.forecast(target_lag_weeks)[-1]. 3. Compute seasonal_naive: find the observation closest to (target_end_date - 364 days). If within 21 days, seasonal_naive = that value; else seasonal_naive = None. 4. If seasonal_naive is not None and hw_forecast is finite: prediction = 0.6 * hw_forecast + 0.4 * seasonal_naive. 5. If seasonal_naive is None: prediction = hw_forecast. 6. If n < 104 (HW not fit): use seasonal_naive if available, else mean(y). 7. Clip to max(0, prediction). Fallback: if any step fails, use seasonal_naive if available, else mean(y).", "rationale": "In the short_lag fixed input, the last 6 weeks show a steep rise (30, 30, 70, 130, 89, 142) while the seasonal naive anchor at 2023-11-25 is 459. The damped HW trend will likely predict well below 459, suggesting the blend will pull the forecast upward toward the seasonal peak, reducing MAE if the true value is elevated.", "title": "Blend Holt-Winters with seasonal naive anchor", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2024-11-02"], "expected": "prediction equals 0.6 * hw_forecast + 0.4 * 459, a strict convex combination of the HW forecast and the 2023-11-25 value (459), so prediction < 459 when hw_forecast < 459 and prediction > hw_forecast when 459 > hw_forecast."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 436.27131634148066. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Holt-Winters additive seasonal exponential smoothing (period=52) for weekly
California influenza hospital admissions forecasting.

Model: Exponential smoothing with additive damped trend and additive 52-week
seasonal components. Uses statsmodels.tsa.holtwinters.ExponentialSmoothing
with initialization_method='estimated' and damped_trend=True.

Applicability:
- For histories with >= 104 rows (2 full seasons): fits Holt-Winters with
  damped trend and forecasts target_lag_weeks steps ahead.
- For histories with < 104 rows: falls back to seasonal naive (closest
  observation to target_end_date - 364 days; if none within 21 days, uses
  overall mean).

The damped trend prevents linear extrapolation bias for long-lag origins.
The seasonal component adapts to recent history and captures year-to-year
variation in the flu season shape. For long-lag cases (e.g., April data
forecasting November), the seasonal component provides the appropriate
peak adjustment while the level reflects the most recent observed state.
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
    target_lag_weeks = round((target_end_date - last_date).days / 7)
    target_lag_weeks = max(1, target_lag_weeks)

    prediction = None

    # Try Holt-Winters if we have enough data (at least 2 full seasons)
    if n >= 104:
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

    # Fallback: seasonal naive
    if prediction is None or not np.isfinite(prediction):
        target_minus_52w = target_end_date - pd.Timedelta(days=364)
        date_diffs = np.abs((dates - target_minus_52w).days).values
        idx = int(np.argmin(date_diffs))
        if date_diffs[idx] <= 21:
            prediction = float(y[idx])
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
