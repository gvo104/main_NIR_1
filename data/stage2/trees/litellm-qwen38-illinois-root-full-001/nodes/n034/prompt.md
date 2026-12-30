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

sample_id: n034. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n016-d000", "hypothesis": "A parametric Holt-Winters additive seasonal model captures the full 52-week seasonal shape and recent trend simultaneously, outperforming the parent's single-point seasonal lookup. For the 28 short-lag origins (14-day horizon), the model uses the recent upward/downward trend and seasonal position to produce a more accurate 2-week-ahead forecast. Expected MAE improvement of 30-50 points over the parent's 308.50, approaching the ancestor n007's 252.94.", "implementation_instructions": "1. Read ./input/history.csv (parse date column) and ./input/task.json (extract target_end_date). 2. Sort history by date, deduplicate keeping last. 3. Reindex to a complete weekly Saturday grid from first to last date; interpolate missing values linearly, then ffill. 4. Compute steps = (target_end_date - last_date).days // 7. If steps <= 0, return last value. 5. If n_obs >= 105: fit ExponentialSmoothing(y, trend='add', seasonal='add', seasonal_periods=52, initialization_method='estimated'). Forecast steps ahead, take last value. 6. If n_obs < 105 or seasonal fit fails: fit ExponentialSmoothing(y, trend='add', damped_trend=True, initialization_method='estimated'). Forecast steps ahead, take last value. 7. Clamp to max(0, forecast). 8. Write {'prediction': float(forecast)} to ./working/prediction.json. Fallback: if all fits raise exceptions, return the last observation value.", "rationale": "Ancestor n007 (Holt-Winters Additive Seasonal) achieved MAE 252.94, which is 55.5 points better than the parent's 308.50. The parent's single-point YoY lookup discards the full seasonal curve and trend information, relying on one observation to represent the entire seasonal context. The in-sharp-rising short_lag case (values 2,1,5,12,27,34) shows a strong trend that a parametric model captures better than a ratio of two points.", "title": "Holt-Winters Additive Seasonal as Primary Method", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "Forecast > 34 (the last observation on 2024-11-09), since the recent 6-week trend is strongly upward (2 to 34) and Holt-Winters extrapolates this trend forward 2 weeks."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 308.4973067854108. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal Naive with YoY Peak Scaling for weekly Illinois influenza hospital admissions.

Mechanism:
  - Read history.csv and task.json. Parse target_end_date.
  - Sort history by date, deduplicate.
  - Identify last_obs_date and last_obs_value from the final row.
  - Compute target_last_year = target_end_date - 364 days.
  - Find the row in history whose date is closest to target_last_year (within +/- 7 days); call its value ly_target.
  - Compute ref_last_year = last_obs_date - 364 days.
  - Find the row closest to ref_last_year (within +/- 7 days); call its value ly_ref.
  - If ly_ref > 0: scale = last_obs_value / ly_ref. Else: scale = 1.0.
  - forecast = ly_target * scale.
  - Fallback: if ly_target is not found (no row within 7 days of target_last_year), use Holt-Winters.
  - Clamp forecast to >= 0.
  - Write to ./working/prediction.json.

Applicability:
  - For long-lag origins (161-203 days), the YoY scaling captures the year-to-year flu intensity
    shift that a parametric seasonal model may under- or over-estimate when extrapolating 23-29 weeks.
  - For short-lag origins, the approach degenerates to a seasonal naive (last year's value at the
    target date scaled by the recent YoY ratio), which is still a reasonable baseline.

Deviation from planner:
  - The planner's check confirms 364-day (52-week) offsets are correct for weekly data.
  - The +/- 7 day tolerance ensures robustness to minor date misalignments.
"""

import json
import os
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def find_closest_value(history, target_date, tolerance_days=7):
    """Find the admissions value in history closest to target_date within tolerance.

    Returns None if no row is within the tolerance window.
    """
    diffs = (history["date"] - target_date).abs()
    min_diff = diffs.min()
    if min_diff <= pd.Timedelta(days=tolerance_days):
        idx = diffs.idxmin()
        return float(history.loc[idx, "admissions"])
    return None


def holt_winters_fallback(history, target_end_date):
    """Parent's Holt-Winters approach used as fallback when seasonal naive is unavailable."""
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
        return float(y[-1])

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
            forecast = float(fit.forecast(steps)[-1])
        except Exception:
            model = ExponentialSmoothing(
                y, trend="add", damped_trend=True, initialization_method="estimated"
            )
            fit = model.fit()
            forecast = float(fit.forecast(steps)[-1])
    else:
        model = ExponentialSmoothing(
            y, trend="add", damped_trend=True, initialization_method="estimated"
        )
        fit = model.fit()
        forecast = float(fit.forecast(steps)[-1])

    return max(0.0, forecast)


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

    # Compute target_last_year = target_end_date - 364 days
    target_last_year = target_end_date - pd.Timedelta(days=364)

    # Find ly_target: value from last year near the target date
    ly_target = find_closest_value(history, target_last_year, tolerance_days=7)

    if ly_target is None:
        # Fallback: history too short to cover last year's target date
        forecast = holt_winters_fallback(history, target_end_date)
    else:
        # Compute ref_last_year = last_obs_date - 364 days
        ref_last_year = last_obs_date - pd.Timedelta(days=364)

        # Find ly_ref: value from last year near the last observation date
        ly_ref = find_closest_value(history, ref_last_year, tolerance_days=7)

        if ly_ref is not None and ly_ref > 0:
            scale = last_obs_value / ly_ref
        else:
            # No valid reference from last year; use unscaled seasonal naive
            scale = 1.0

        forecast = ly_target * scale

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
