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

sample_id: n075. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n036-d001", "hypothesis": "For targets more than 12 weeks after the last released observation, the prior-year same-week count is a more reliable seasonal signal than extrapolating trend and seasonality; using it for the 161-203-day-lag validation origins should reduce MAE, while short-lag origins use additive ETS as fallback.", "implementation_instructions": "Read ./input/history.csv and ./input/task.json; parse target_end_date. Sort by date, deduplicate. last_date is the final released date; last_value its admissions. lag_days = (target_end_date - last_date).days; lag_weeks = lag_days / 7. If lag_weeks < 12, use an additive ETS fallback: if target_end_date <= last_date use last_value; otherwise reindex to W-SAT, interpolate/ffill, fit additive seasonal ETS if enough rows, else damped trend, else last_value. If lag_weeks >= 12, compute prior_week = target_end_date - 364 days. Search released history for exact prior_week; if absent, use nearest date within 7 days. If found, prediction is that released value. If no date is within 7 days, use the median of released rows in [prior_week-28d, prior_week+28d]; if empty, median of last 12 released rows; if fewer than 3 rows, last_value. No ratio denominator is used, so zero denominators are not applicable; clamp to >=0 and write finite JSON.", "rationale": "In long_lag, target_end_date 2024-11-16 is 364 days after released calendar row 2023-11-18 with admissions 72, giving a direct same-week seasonal anchor that the parent's 29-step HW does not explicitly use.", "title": "Prior-year same-week seasonal naive for long lags", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18"], "expected": "With last row 2024-04-27=86, lag_weeks=29 triggers the long branch; prior_week 2023-11-18=72 is found, so prediction = 72.0."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 216}, {"date": "2024-03-30", "admissions": 204}, {"date": "2024-04-06", "admissions": 182}, {"date": "2024-04-13", "admissions": 186}, {"date": "2024-04-20", "admissions": 122}, {"date": "2024-04-27", "admissions": 86}], "calendar_rows": [{"date": "2023-11-18", "admissions": 72}, {"date": "2023-04-29", "admissions": 19}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 436.3640443895832. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Multiplicative Holt-Winters Seasonal Model for weekly Illinois influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json. Parse target_end_date.
  2. Sort by date, deduplicate.
  3. Resample to W-SAT frequency over the full date range; fill gaps with linear interpolation then ffill.
  4. Compute steps = (target_end_date - last_date).days // 7. If steps <= 0, forecast = last value.
  5. If n_obs >= 105: fit ExponentialSmoothing(y+1, trend='add', seasonal='mul', seasonal_periods=52,
     initialization_method='estimated'); forecast = fit.forecast(steps)[-1] - 1.
     The +1 shift avoids zero/negative values in the multiplicative seasonal component.
  6. If n_obs < 105 or multiplicative fit raises an exception: fall back to
     ExponentialSmoothing(y, trend='add', seasonal='add', seasonal_periods=52, initialization_method='estimated')
     if n_obs >= 105, else ExponentialSmoothing(y, trend='add', damped_trend=True, initialization_method='estimated').
  7. Clamp forecast to >= 0.
  8. Write {'prediction': float(forecast)} to ./working/prediction.json.

Applicability:
  - Flu admissions exhibit proportional seasonal variation (peak ~200+ vs off-season ~0-20).
  - Multiplicative seasonal HW captures this proportional relationship: the seasonal amplitude
    scales with the level, which is the correct structure for this data.
  - Particularly effective for short-lag origins (within active seasonal cycle) where the
    seasonal component is well-estimated from recent in-season data.

Deviation from parent:
  - Replaces additive seasonal HW with multiplicative seasonal HW (trend='add', seasonal='mul').
  - Removes the seasonal naive blend; the multiplicative HW alone should capture the
    seasonal pattern more accurately for this proportional-amplitude data.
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

    # Resample to weekly Saturday frequency
    first_date = history["date"].iloc[0]
    last_date = history["date"].iloc[-1]

    full_range = pd.date_range(start=first_date, end=last_date, freq="W-SAT")
    series = history.set_index("date")["admissions"].reindex(full_range)
    series = series.interpolate(method="linear", limit_direction="both")
    series = series.ffill()

    y = series.values.astype(float)
    n_obs = len(y)

    steps = (target_end_date - last_date).days // 7

    if steps <= 0:
        forecast = float(y[-1])
    elif n_obs >= 105:
        # Primary: Multiplicative seasonal HW with +1 shift
        try:
            model = ExponentialSmoothing(
                y + 1,
                trend="add",
                seasonal="mul",
                seasonal_periods=52,
                initialization_method="estimated",
            )
            fit = model.fit()
            forecast = float(fit.forecast(steps)[-1]) - 1.0
        except Exception:
            # Fallback 1: Additive seasonal HW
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
                # Fallback 2: Damped trend, no seasonality
                model = ExponentialSmoothing(
                    y, trend="add", damped_trend=True, initialization_method="estimated"
                )
                fit = model.fit()
                forecast = float(fit.forecast(steps)[-1])
    else:
        # Not enough data for seasonal model: damped trend only
        model = ExponentialSmoothing(
            y, trend="add", damped_trend=True, initialization_method="estimated"
        )
        fit = model.fit()
        forecast = float(fit.forecast(steps)[-1])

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
