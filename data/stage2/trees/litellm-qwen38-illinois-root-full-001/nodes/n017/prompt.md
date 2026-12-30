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

sample_id: n017. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n007-d001", "hypothesis": "Blending the parent's Holt-Winters forecast with a seasonal-naive-with-YoY-scaling forecast, using weights that shift toward seasonal naive as the lag from last observation increases, should reduce error on long-lag origins (where parametric extrapolation is weakest) while preserving the parent's strong short-lag performance. Expected effect: lower MAE on the 7 long-lag origins with minimal change on the 28 short-lag origins.", "implementation_instructions": "1. Read history.csv and task.json as in parent. 2. Compute HW forecast using the parent's exact logic (ExponentialSmoothing trend='add', seasonal='add', periods=52, or damped Holt fallback if <105 obs). 3. Compute SN forecast: find ly_target (nearest Saturday to target_end_date-364d in history) and ly_ref (nearest Saturday to last_obs_date-364d in history). scale = last_obs_value/ly_ref if ly_ref>0 else 1.0. sn_forecast = ly_target * scale. If ly_target not found, set sn_forecast = hw_forecast (degenerate). 4. lag_days = (target_end_date - last_obs_date).days. 5. If lag_days <= 21: w_hw=0.8, w_sn=0.2. If lag_days > 21: w_hw=0.3, w_sn=0.7. 6. forecast = w_hw*hw_forecast + w_sn*sn_forecast. 7. Clamp to >= 0. 8. Write to ./working/prediction.json.", "rationale": "The 28 short-lag origins (14-day lag) have recent in-season data that Holt-Winters exploits well; the 7 long-lag origins require 23-29 week extrapolation where the seasonal component's fixed additive offsets are less reliable than a direct calendar lookup scaled by observed intensity change. An adaptive blend preserves both strengths without committing to one mechanism.", "title": "Lag-Adaptive Blend of Holt-Winters and Seasonal Naive", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "lag_days=14<=21 so w_hw=0.8; SN component = 102*(34/54)≈64; final forecast = 0.8*HW + 0.2*64, a convex combination between the two"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 252.94453392927645. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Holt-Winters Additive Seasonal Exponential Smoothing for weekly Illinois influenza hospital admissions.

Mechanism:
  - Read history.csv and task.json. Parse target_end_date.
  - Sort history by date. Resample to weekly frequency (Saturday) using reindex on a full weekly date range from first to last observation; fill missing with linear interpolation, then forward-fill.
  - If total observations >= 105 (2 full seasons + 1): fit statsmodels ExponentialSmoothing with trend='add', seasonal='add', seasonal_periods=52. Forecast to target_end_date.
  - If fewer than 105 observations (fallback): fit Holt without seasonality (damped trend) and extrapolate.
  - Clamp forecast to >= 0.
  - Write to ./working/prediction.json.

Applicability:
  - Leverages the full 1-2 year seasonal pattern to forecast the annual flu cycle.
  - For short-lag origins (in-season, trending), the seasonal component provides the correct level.
  - For long-lag origins, the seasonal component provides the correct November/peak level without relying on trend extrapolation from spring.

Deviation from planner:
  - Uses initialization_method='estimated' (default MLE) rather than explicit initial_level_method/initial_trend_method, as the latter parameters may not be available in all statsmodels versions. The MLE approach jointly optimizes initial values with smoothing parameters, which is generally more robust.
"""

import json
import os
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def main():
    # Read inputs
    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Ensure output directory exists
    os.makedirs("./working", exist_ok=True)

    # Sort by date and remove potential duplicates (keep last)
    history = (
        history.sort_values("date")
        .drop_duplicates(subset="date", keep="last")
        .reset_index(drop=True)
    )

    # Resample to weekly frequency (Saturday)
    first_date = history["date"].iloc[0]
    last_date = history["date"].iloc[-1]

    # Create full weekly range of Saturdays
    full_range = pd.date_range(start=first_date, end=last_date, freq="W-SAT")

    # Reindex to full range
    series = history.set_index("date")["admissions"].reindex(full_range)

    # Fill missing: linear interpolation then forward-fill
    series = series.interpolate(method="linear", limit_direction="both")
    series = series.ffill()

    y = series.values.astype(float)
    n_obs = len(y)

    # Compute forecast steps (number of weeks from last observation to target)
    steps = (target_end_date - last_date).days // 7

    if steps <= 0:
        # Target is at or before last observation; return last value
        forecast = float(y[-1])
    elif n_obs >= 105:
        # Holt-Winters additive seasonal model
        try:
            model = ExponentialSmoothing(
                y,
                trend="add",
                seasonal="add",
                seasonal_periods=52,
                initialization_method="estimated",
            )
            fit = model.fit()
            forecast = float(fit.forecast(steps)[-1])
        except Exception:
            # Fallback to Holt with damped trend (no seasonality)
            model = ExponentialSmoothing(
                y, trend="add", damped_trend=True, initialization_method="estimated"
            )
            fit = model.fit()
            forecast = float(fit.forecast(steps)[-1])
    else:
        # Fallback: Holt with damped trend (no seasonality)
        model = ExponentialSmoothing(
            y, trend="add", damped_trend=True, initialization_method="estimated"
        )
        fit = model.fit()
        forecast = float(fit.forecast(steps)[-1])

    # Clamp to nonnegative
    forecast = max(0.0, forecast)

    # Write output
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(forecast)}, f)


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
