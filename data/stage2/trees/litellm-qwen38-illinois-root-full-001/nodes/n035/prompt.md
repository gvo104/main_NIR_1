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

sample_id: n035. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n016-d001", "hypothesis": "Averaging the year-over-year ratio over the last 3-4 available weeks (instead of a single point) reduces variance in the scale factor, producing a more stable forecast. For short-lag origins, this smooths out weekly noise in the ratio. For long-lag origins, it better represents the overall seasonal intensity shift between years. Expected modest improvement over the parent, particularly on origins where the single-week ratio is an outlier.", "implementation_instructions": "1. Read ./input/history.csv and ./input/task.json. Parse target_end_date. 2. Sort history by date, deduplicate. 3. Compute target_last_year = target_end_date - 364 days. Find ly_target: the admissions value in history closest to target_last_year (within +/-7 days). If not found, fall back to Holt-Winters (same as parent). 4. For the last min(4, available) observations in history, compute for each: the corresponding last-year date (obs_date - 364 days), find the closest history value within +/-7 days. If found and > 0, compute ratio = obs_value / ly_value. 5. Compute scale = mean of all valid ratios. If no valid ratios, set scale = 1.0. 6. forecast = ly_target * scale. 7. Clamp to max(0, forecast). 8. Write to ./working/prediction.json. Fallback for missing ly_target: use Holt-Winters additive seasonal (period=52) if n_obs>=105, else damped trend.", "rationale": "The parent uses only the last observation (86 on 2024-04-27) divided by last year's same-period value (19 on 2023-04-29) to get scale=4.53. A single week's ratio is noisy; the preceding weeks (186, 182, 122) likely have their own YoY ratios that, when averaged, give a more representative scale. The long_lag case shows the last 6 weeks declining from 216 to 86, so the single-point ratio at the tail may overstate the overall seasonal shift.", "title": "Multi-Week YoY Ratio Seasonal Naive", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2024-04-20", "2024-04-13"], "expected": "Forecast > 72 (the value at 2023-11-18, last year's target date), because all recent YoY ratios are well above 1 (this year's flu season is far more intense than 2023 at the comparable April period: 86 vs 19, 122 vs ~15, 186 vs ~20)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 216}, {"date": "2024-03-30", "admissions": 204}, {"date": "2024-04-06", "admissions": 182}, {"date": "2024-04-13", "admissions": 186}, {"date": "2024-04-20", "admissions": 122}, {"date": "2024-04-27", "admissions": 86}], "calendar_rows": [{"date": "2023-11-18", "admissions": 72}, {"date": "2023-04-29", "admissions": 19}]}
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
