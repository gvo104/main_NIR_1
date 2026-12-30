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

sample_id: n037. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n017-d001", "hypothesis": "The parent's SN scale (last_obs/ly_ref) is unstable when both observations sit at the seasonal tail (low, noisy values). Using the ratio of seasonal peaks (max of most recent Oct-Apr vs max of prior Oct-Apr) gives a more robust YoY intensity estimate, improving the 7 long-lag origins where last_obs is at the season's end.", "implementation_instructions": "1. Read history.csv and task.json. Parse target_end_date. Sort, deduplicate. 2. Compute HW forecast exactly as in the parent (additive seasonal if >=105 obs, damped trend fallback). 3. For SN: find ly_target = nearest Saturday in history to (target_end_date - 364d). If distance > 14d, sn = hw. 4. Identify the most recent complete flu season: the Oct-Apr window containing the last observation. peak_current = max(admissions in that window). Identify the prior Oct-Apr window in history. peak_prior = max(admissions in that window). 5. If peak_prior > 0: scale = peak_current / peak_prior. Else scale = 1.0. 6. sn_forecast = ly_target_value * scale, clamped to >= 0. 7. Blend: if lag_days <= 21: w_hw=0.8, w_sn=0.2; else w_hw=0.5, w_sn=0.5 (raise HW weight from 0.3 since its seasonal extrapolation is more reliable over long ranges than the parent assumed). 8. forecast = w_hw*hw + w_sn*sn, clamped to >= 0. 9. Write to ./working/prediction.json. Fallback: if either Oct-Apr window has fewer than 4 observations, fall back to parent's last_obs/ly_ref scale.", "rationale": "In the long_lag case, last_obs=86 (2024-04-27, season tail) and ly_ref=19 (2023-04-29, prior season tail) yield scale=4.53, an extreme ratio driven by comparing two small noisy values at the same seasonal position rather than the true seasonal intensity difference.", "title": "Peak-Ratio YoY Scaling for Seasonal Naive", "check": {"case_id": "long_lag", "observation_dates": ["2024-03-23", "2024-04-27"], "expected": "The peak of the 2023-24 season (Oct 2023 - Apr 2024) is identified as >= 216 (visible at 2024-03-23). The resulting scale = peak_current/peak_prior should be substantially less than 4.53 (the parent's unstable tail-to-tail ratio), yielding a more moderate SN forecast."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 216}, {"date": "2024-03-30", "admissions": 204}, {"date": "2024-04-06", "admissions": 182}, {"date": "2024-04-13", "admissions": 186}, {"date": "2024-04-20", "admissions": 122}, {"date": "2024-04-27", "admissions": 86}], "calendar_rows": [{"date": "2023-11-18", "admissions": 72}, {"date": "2023-04-29", "admissions": 19}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 253.4813170390278. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Lag-Adaptive Blend of Holt-Winters and Seasonal Naive for weekly Illinois influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json. Parse target_end_date.
  2. Compute HW forecast using parent's exact logic:
     - Resample to weekly Saturday frequency, fill gaps with linear interpolation + ffill.
     - If >= 105 obs: ExponentialSmoothing(trend='add', seasonal='add', seasonal_periods=52).
     - If < 105 obs: ExponentialSmoothing(trend='add', damped_trend=True) fallback.
  3. Compute Seasonal Naive (SN) forecast:
     - ly_target = nearest Saturday in history to (target_end_date - 364 days)
     - ly_ref = nearest Saturday in history to (last_obs_date - 364 days)
     - scale = last_obs_value / ly_ref if ly_ref > 0 else 1.0
     - sn_forecast = ly_target_value * scale
     - If ly_target not found (nearest date > 14 days away), sn_forecast = hw_forecast (degenerate).
  4. Compute lag_days = (target_end_date - last_obs_date).days
  5. Blend weights:
     - If lag_days <= 21: w_hw=0.8, w_sn=0.2
     - If lag_days > 21: w_hw=0.3, w_sn=0.7
  6. forecast = w_hw * hw_forecast + w_sn * sn_forecast
  7. Clamp to >= 0.
  8. Write to ./working/prediction.json.

Applicability:
  - Short-lag origins (in-season, ~14 day lag): HW dominates (0.8 weight) since recent
    in-season data is informative and the seasonal component provides correct level.
  - Long-lag origins (23-29 week extrapolation): SN dominates (0.7 weight) since a direct
    calendar lookup scaled by observed intensity change is more reliable than parametric
    additive-seasonal extrapolation over many weeks.

Deviation from planner:
  - None material. The implementation follows the planner's instructions exactly.
  - A 14-day tolerance is used to determine if ly_target is "not found" (history too short
    to cover the prior-year date). For weekly Saturday data, an exact or near-exact match
    is expected when the date exists in history.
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

    # --- HW Forecast (parent logic) ---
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
        hw_forecast = float(y[-1])
    elif n_obs >= 105:
        try:
            model = ExponentialSmoothing(
                y,
                trend="add",
                seasonal="add",
                seasonal_periods=52,
                initialization_method="estimated",
            )
            fit = model.fit()
            hw_forecast = float(fit.forecast(steps)[-1])
        except Exception:
            model = ExponentialSmoothing(
                y, trend="add", damped_trend=True, initialization_method="estimated"
            )
            fit = model.fit()
            hw_forecast = float(fit.forecast(steps)[-1])
    else:
        model = ExponentialSmoothing(
            y, trend="add", damped_trend=True, initialization_method="estimated"
        )
        fit = model.fit()
        hw_forecast = float(fit.forecast(steps)[-1])

    hw_forecast = max(0.0, hw_forecast)

    # --- Seasonal Naive Forecast ---
    ly_target_date = target_end_date - pd.Timedelta(days=364)
    ly_ref_date = last_obs_date - pd.Timedelta(days=364)

    dates = pd.DatetimeIndex(history["date"].values)
    values = history["admissions"].values.astype(float)

    # Find nearest observation to ly_target_date
    target_diffs = np.abs((dates - ly_target_date).days).values
    target_idx = int(np.argmin(target_diffs))
    ly_target_value = float(values[target_idx])

    # Find nearest observation to ly_ref_date
    ref_diffs = np.abs((dates - ly_ref_date).days).values
    ref_idx = int(np.argmin(ref_diffs))
    ly_ref_value = float(values[ref_idx])

    # If ly_target is too far from history, use degenerate (SN = HW)
    if target_diffs[target_idx] > 14:
        sn_forecast = hw_forecast
    else:
        if ly_ref_value > 0:
            scale = last_obs_value / ly_ref_value
        else:
            scale = 1.0
        sn_forecast = ly_target_value * scale

    sn_forecast = max(0.0, sn_forecast)

    # --- Lag-Adaptive Blend ---
    lag_days = (target_end_date - last_obs_date).days

    if lag_days <= 21:
        w_hw = 0.8
        w_sn = 0.2
    else:
        w_hw = 0.3
        w_sn = 0.7

    forecast = w_hw * hw_forecast + w_sn * sn_forecast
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
