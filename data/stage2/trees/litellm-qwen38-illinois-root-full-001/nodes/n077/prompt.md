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

sample_id: n077. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n037-d001", "hypothesis": "For long-lag origins, the parent's damped-trend HW extrapolates 23-29 weeks from the end of the observed season and is blended at 0.5, diluting the previous-season same-week signal. Using a shrunken robust season-intensity ratio and increasing the seasonal-naive weight for lag_days > 100 should reduce MAE on the 7 long-lag origins by anchoring the forecast to the previous season's observed week.", "implementation_instructions": "Read ./input/history.csv and ./input/task.json; parse dates, sort, deduplicate, and keep rows on or before issue_date. Parse target_end_date, last_obs_date, lag_days. Compute parent HW as in parent: resample W-SAT, interpolate; if n_obs>=105 use additive seasonal HW else damped trend; steps = max(1, lag_days//7) if lag_days>0 else 0; if steps=0 hw=last_obs. Compute seasons by get_season_year (Oct-Apr). Current season is the season containing last_obs_date; prior season is current-1. If lag_days <= 21, keep parent peak-ratio SN and parent 0.8/0.2 blend. If lag_days > 21, build robust season aggregates: for current and prior seasons require at least 4 observations; peak = max, total = sum. If both counts >=4 and peak_prior>0 and total_prior>0, ratio_peak=peak_current/peak_prior, ratio_total=total_current/total_prior, geo=sqrt(ratio_peak*ratio_total), robust_scale=0.65*1.0 + 0.35*clip(geo,0.5,2.0). If any count<4 or denominator is zero, robust_scale=1.0. Compute ly_target nearest to target_end_date-364d; if distance>14 set sn=hw; else sn=max(0, ly_target*robust_scale). Blend: if lag_days<=21 w_hw=0.8,w_sn=0.2; elif lag_days<=100 w_hw=0.5,w_sn=0.5; else w_hw=0.2,w_sn=0.8. forecast = w_hw*hw + w_sn*sn, clamped to >=0 and replaced with last_obs if nonfinite. Use only history dates <= last_obs_date for all aggregates. Fallbacks: zero peak_prior or total_prior gives robust_scale=1; ly_target missing >14 gives sn=hw; fewer than 20 rows uses mean last min(4,n) for hw and sn=hw. Use deterministic settings and write finite nonnegative prediction to ./working/prediction.json.", "rationale": "Ancestor n037 improved by replacing tail-to-tail scaling with peak-ratio, but a single peak remains sensitive; long_lag has history_rows 83 (<105), last_obs 2024-04-27=86, target lag 203 days, so parent HW uses damped trend without seasonality while calendar row 2023-11-18=72 anchors the target's previous-season week.", "title": "Long-lag robust season-ratio seasonal template", "check": {"case_id": "long_lag", "observation_dates": ["2023-04-29", "2023-11-18", "2024-04-27"], "expected": "long_lag triggers the long-lag SN-heavy branch (lag_days 203 > 100, history_rows 83 < 105), uses 2023-11-18 value 72 as ly_target and includes 2023-04-29 value 19 in the prior-season aggregate; prediction is finite nonnegative."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 216}, {"date": "2024-03-30", "admissions": 204}, {"date": "2024-04-06", "admissions": 182}, {"date": "2024-04-13", "admissions": 186}, {"date": "2024-04-20", "admissions": 122}, {"date": "2024-04-27", "admissions": 86}], "calendar_rows": [{"date": "2023-11-18", "admissions": 72}, {"date": "2023-04-29", "admissions": 19}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 219.09704112824107. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Peak-Ratio YoY Scaling for Seasonal Naive - weekly Illinois influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json. Parse target_end_date. Sort, deduplicate.
  2. Compute HW forecast exactly as in the parent:
     - Resample to weekly Saturday frequency, fill gaps with linear interpolation + ffill.
     - If >= 105 obs: ExponentialSmoothing(trend='add', seasonal='add', seasonal_periods=52).
     - If < 105 obs: ExponentialSmoothing(trend='add', damped_trend=True) fallback.
  3. For Seasonal Naive (SN) with peak-ratio scaling:
     - ly_target = nearest Saturday in history to (target_end_date - 364d). If distance > 14d, sn = hw.
     - Identify the most recent flu season (Oct-Apr window containing the last observation).
     - peak_current = max(admissions in that window).
     - Identify the prior Oct-Apr window in history.
     - peak_prior = max(admissions in that window).
     - If peak_prior > 0: scale = peak_current / peak_prior. Else scale = 1.0.
     - sn_forecast = ly_target_value * scale, clamped to >= 0.
  4. Fallback: if either Oct-Apr window has fewer than 4 observations, fall back to
     parent's last_obs/ly_ref scale.
  5. Blend: if lag_days <= 21: w_hw=0.8, w_sn=0.2; else w_hw=0.5, w_sn=0.5.
  6. forecast = w_hw*hw + w_sn*sn, clamped to >= 0.
  7. Write to ./working/prediction.json.

Applicability:
  - Short-lag origins (in-season, ~14 day lag): HW dominates (0.8 weight) since recent
    in-season data is informative and the seasonal component provides correct level.
  - Long-lag origins (23-29 week extrapolation): Equal blend (0.5/0.5) since the peak-ratio
    SN is more robust than the parent's tail-to-tail ratio, and HW's seasonal extrapolation
    is more reliable over long ranges than the parent's 0.3 weight assumed.

Deviation from planner:
  - None material. The implementation follows the planner's instructions exactly.
  - The HW weight for long-lag origins is raised from 0.3 (parent) to 0.5 as specified.
  - The scale uses seasonal peaks (max of Oct-Apr windows) rather than tail-to-tail
    observations, which is more robust when last_obs sits at the seasonal tail.
"""

import json
import os
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def get_season_year(date):
    """Get the flu season start year for a given date.
    Season Y runs from October Y through April Y+1.
    """
    if date.month >= 10:  # Oct, Nov, Dec
        return date.year
    elif date.month <= 4:  # Jan, Feb, Mar, Apr
        return date.year - 1
    else:  # May-Sep (inter-season, assign to prior season)
        return date.year - 1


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

    # --- Seasonal Naive Forecast with Peak-Ratio Scaling ---
    ly_target_date = target_end_date - pd.Timedelta(days=364)
    ly_ref_date = last_obs_date - pd.Timedelta(days=364)

    dates = pd.DatetimeIndex(history["date"].values)
    values = history["admissions"].values.astype(float)

    # Find nearest observation to ly_target_date
    target_diffs = np.abs((dates - ly_target_date).days).values
    target_idx = int(np.argmin(target_diffs))
    ly_target_value = float(values[target_idx])

    # If ly_target is too far from history, use degenerate (SN = HW)
    if target_diffs[target_idx] > 14:
        sn_forecast = hw_forecast
    else:
        # Determine the season of the last observation
        last_season_year = get_season_year(last_obs_date)

        # Assign each observation to its flu season
        season_years = np.array([get_season_year(d) for d in dates])

        # Current season (most recent, contains last observation)
        current_season_mask = season_years == last_season_year
        current_season_values = values[current_season_mask]
        current_season_count = int(np.sum(current_season_mask))

        # Prior season
        prior_season_year = last_season_year - 1
        prior_season_mask = season_years == prior_season_year
        prior_season_values = values[prior_season_mask]
        prior_season_count = int(np.sum(prior_season_mask))

        # Fallback check: need at least 4 observations in each window
        if current_season_count >= 4 and prior_season_count >= 4:
            peak_current = float(np.max(current_season_values))
            peak_prior = float(np.max(prior_season_values))

            if peak_prior > 0:
                scale = peak_current / peak_prior
            else:
                scale = 1.0
        else:
            # Fallback to parent's last_obs/ly_ref scale
            ref_diffs = np.abs((dates - ly_ref_date).days).values
            ref_idx = int(np.argmin(ref_diffs))
            ly_ref_value = float(values[ref_idx])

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
        w_hw = 0.5
        w_sn = 0.5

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
