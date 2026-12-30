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

sample_id: n071. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n034-d001", "hypothesis": "For origins where the latest released observation is more than 12 weeks before target_end_date, the seven long-lag origins at 161-203 days, the 52-week flu cycle is more informative than extrapolating a damped trend many weeks forward. Anchoring on the same week in prior years should lower long-horizon MAE.", "implementation_instructions": "Read, sort, deduplicate, and reindex history as in the parent. Compute base as parent: seasonal HW when grid length >= 105, otherwise damped trend; fallback last value. Let gap_days = (target_end_date - last_date).days. If gap_days >= 140: for offsets 364, 728, and 1092 days, candidate = target_end_date - offset; in the dated history find exact candidate, else nearest date within 7 days, ties earlier; collect found admissions. Do not use unbounded ratio scaling. If at least one prior value exists, anchor = median(values); otherwise anchor = None. Compute adjustment only if anchor is finite: if last_date - 364 has a found prior, adj = 0.10 * (last_value - prior_last), clipped to [-0.25*anchor, 0.25*anchor] when anchor > 0, else adj = 0; otherwise adj = 0. If anchor is finite, forecast = anchor + adj; else forecast = base. If forecast is not finite, use base, then last value. Clamp to finite nonnegative and write prediction.json.", "rationale": "The long_lag fixed input has last observation 2024-04-27=86, target 2024-11-16, and calendar prior 2023-11-18=72. The parent's n_obs<105 fallback uses a damped trend and discards this calendar prior; the parent result also repeats n007, so a distinct seasonal mechanism is needed.", "title": "Long-gap calendar seasonal anchor", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "Because gap_days=203 triggers the long-gap branch, target 2024-11-16 maps to prior week 2023-11-18=72 and last 2024-04-27=86 maps to 2023-04-29=19; the code uses the seasonal anchor plus capped adjustment instead of the parent damped-trend fallback."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 216}, {"date": "2024-03-30", "admissions": 204}, {"date": "2024-04-06", "admissions": 182}, {"date": "2024-04-13", "admissions": 186}, {"date": "2024-04-20", "admissions": 122}, {"date": "2024-04-27", "admissions": 86}], "calendar_rows": [{"date": "2023-11-18", "admissions": 72}, {"date": "2023-04-29", "admissions": 19}]}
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
