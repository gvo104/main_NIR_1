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

sample_id: n070. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n034-d000", "hypothesis": "For the 28 origins with a 14-day target gap, admissions during winter onset can follow short-term momentum. When the last three weekly admissions rise, blending the parent Holt-Winters estimate with a six-week linear trend should reduce MAE on accelerating short-lag weeks.", "implementation_instructions": "Read ./input/history.csv and ./input/task.json; parse target_end_date; sort and deduplicate dates; reindex to a complete W-SAT grid from first to last date, interpolate linearly and ffill. Compute steps = max(0, (target_end_date - last_date).days // 7); if steps <= 0, write the last value. Compute base exactly as parent: if grid length >= 105 fit additive seasonal ExponentialSmoothing with period 52 and forecast steps, otherwise fit damped additive trend; on exception set base to last value. If gap_days = (target_end_date - last_date).days is <= 14 and grid length >= 4, fit a line to the last min(6, len) grid values using x = 0..k-1, set trend = a + b*(k + steps - 1), and if k >= 3, y[-1] > y[-2] > y[-3], and trend > last value, write 0.6*base + 0.4*trend; otherwise write base. If base is not finite, use trend when available, else last value. Clamp to a finite nonnegative number and write prediction.json.", "rationale": "The short_lag fixed input has last six values 2, 1, 5, 12, 27, 34 and target 2024-11-23 is two weeks after 2024-11-09. The parent, which repeats n007, uses only the smoothed seasonal/trend fit and discards the explicit recent slope available at forecast time.", "title": "Short-lag momentum blend", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"], "expected": "Because gap_days=14 and the last three supplied values 12, 27, 34 are strictly increasing, the code enters the increasing-ramp branch and writes 0.6*Holt-Winters + 0.4*six-week linear trend rather than the pure parent estimate."}}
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
Holt-Winters Additive Seasonal model for weekly Illinois influenza hospital admissions.

Mechanism:
  - Read history.csv and task.json. Parse target_end_date.
  - Sort history by date, deduplicate keeping last.
  - Reindex to a complete weekly Saturday grid from first to last date; interpolate missing values linearly, then ffill.
  - Compute steps = (target_end_date - last_date).days // 7. If steps <= 0, return last value.
  - If n_obs >= 105: fit ExponentialSmoothing(y, trend='add', seasonal='add', seasonal_periods=52, initialization_method='estimated'). Forecast steps ahead, take last value.
  - If n_obs < 105 or seasonal fit fails: fit ExponentialSmoothing(y, trend='add', damped_trend=True, initialization_method='estimated'). Forecast steps ahead, take last value.
  - Clamp to max(0, forecast).
  - Write {'prediction': float(forecast)} to ./working/prediction.json.
  - Fallback: if all fits raise exceptions, return the last observation value.

Applicability:
  - For short-lag origins (14-day horizon), the model uses the recent trend and seasonal position
    to produce accurate 2-week-ahead forecasts. The additive trend captures the sharp seasonal
    onset (e.g., values rising from 2 to 34 over 6 weeks in early November).
  - For long-lag origins (up to 203 days), the 52-week seasonal component captures the full
    annual flu pattern, outperforming the parent's single-point YoY lookup which discards
    the full seasonal curve.
  - The additive decomposition is appropriate for influenza admissions where seasonal
    amplitude scales roughly with the base level.

Deviation from planner:
  - None. The implementation follows the planner's instructions directly.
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

    last_obs_date = history["date"].iloc[-1]
    last_obs_value = float(history["admissions"].iloc[-1])

    # Compute forecast horizon in weeks
    steps = (target_end_date - last_obs_date).days // 7

    if steps <= 0:
        forecast = last_obs_value
    else:
        # Reindex to complete weekly Saturday grid to handle missing weeks
        first_date = history["date"].iloc[0]
        full_range = pd.date_range(start=first_date, end=last_obs_date, freq="W-SAT")
        series = history.set_index("date")["admissions"].reindex(full_range)
        series = series.interpolate(method="linear", limit_direction="both")
        series = series.ffill()

        y = series.values.astype(float)
        n_obs = len(y)

        forecast = None

        # Primary: Holt-Winters additive seasonal model (needs >= 2 full seasons)
        if n_obs >= 105:
            try:
                model = ExponentialSmoothing(
                    y,
                    trend="add",
                    seasonal="add",
                    seasonal_periods=52,
                    initialization_method="estimated",
                )
                fit = model.fit()
                fc = fit.forecast(steps)
                forecast = float(fc[-1])
            except Exception:
                forecast = None

        # Fallback: damped trend model (for short history or seasonal fit failure)
        if forecast is None:
            try:
                model = ExponentialSmoothing(
                    y, trend="add", damped_trend=True, initialization_method="estimated"
                )
                fit = model.fit()
                fc = fit.forecast(steps)
                forecast = float(fc[-1])
            except Exception:
                forecast = last_obs_value

    # Clamp to nonnegative
    forecast = max(0.0, float(forecast))

    # Write output
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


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
