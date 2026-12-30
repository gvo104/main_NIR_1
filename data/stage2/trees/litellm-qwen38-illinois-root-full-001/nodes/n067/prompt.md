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

sample_id: n067. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n032-d001", "hypothesis": "On the 28 short-lag origins, relative seasonal intensity is useful when this year and last year are in the same phase, but the parent's unweighted last-3 ratio is vulnerable to small last-year denominators and out-of-phase targets. A recency-weighted, clipped, shrunk YoY ratio gated by phase and lag, with a seasonal-blend fallback, should preserve the parent's useful multiplicative signal while lowering MAE relative to 402.75.", "implementation_instructions": "Read inputs, parse dates, and keep only rows with date <= issue_date. Compute target_end_date, last_obs_date, lag_days, swly_date=target_end_date-364 days, and swly_value as the closest history row within 7 days. Compute trend_forecast and this_year_slope from the last min(6,n) rows as in the parent; if n<3 use the last value or 0. If lag_days>60: forecast=swly_value if not None, else the median of the last min(4,n) values or 0; write a finite nonnegative number and stop. For lag_days<=60, if swly_value is None or swly_value<=0, fall back to trend_forecast if n>=3, else the median of the last min(4,n) values or 0. Otherwise collect ratios from the last min(6,n) observations: for each row date d and value v, find d-364 days within 7 days; include v/last_year_value only when last_year_value>0 and finite; cap each ratio at 4.0; weight by recency, oldest 1 through newest m; compute weighted mean raw_ratio. If no valid ratio exists, fall back to the phase-adaptive blend. If a valid ratio exists, estimate last_year_slope from the row closest to swly_date-14 days within 7 days; if absent, use the closest row before swly_date within 14 days; if absent, treat the slope as missing. If this_year_slope and last_year_slope both have absolute value at least 3 and the same sign, set ratio_used=1+0.7*(raw_ratio-1), clip ratio_used to [0.25,3.0], and forecast=swly_value*ratio_used. If the phase gate fails, use the phase-adaptive blend: weight 0.5 for missing/weak slopes, 0.6 for same sign, 0.4 for opposite; forecast=weight*swly_value+(1-weight)*max(0,trend_forecast). If any value is NaN or infinite, replace it with the median of the last min(4,n) values or 0, clamp to nonnegative, and write prediction.json.", "rationale": "The fixed short_lag case supplies a concrete usable YoY pair: current 2024-11-09=34, counterpart 2023-11-11=54, and target anchor 2023-11-25=102, while both visible recent and last-year movements are rising; the parent's aggregate MAE 402.75 shows its simple ratio path is not robust enough overall.", "title": "Short-lag phase-gated robust YoY ratio", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "With target_lag_days=14, swly_value=102 from 2023-11-25; 2024-11-09=34 matches 2023-11-11=54, producing a valid ratio, and the rising recent/last-year slopes pass the phase gate, so the program takes the short-lag YoY-ratio branch and returns a finite nonnegative value derived from 102 times a shrunk/weighted ratio."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 402.75360265399314. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Multiplicative Seasonal Ratio (YoY Scaling) for weekly Illinois influenza hospital admissions.

Mechanism:
  1. Compute swly_date = target_end_date - 364 days (one year in weeks).
  2. Find the closest history row within ±7 days of swly_date as swly_value.
  3. For each of the last 3 observations in history, compute its SWLY counterpart (date - 364 days)
     and find the closest history row within ±7 days.
  4. For each pair where both values exist and last_year_value > 0, compute ratio = this_year_value / last_year_value.
  5. If at least 1 valid ratio exists: avg_ratio = mean(ratios). forecast = swly_value * avg_ratio.
  6. If no valid ratios (all last_year values are 0 or missing):
     - Short-lag (lag <= 60): fall back to parent's phase-adaptive additive blend.
     - Long-lag (lag > 60): use swly_value directly.
  7. If swly_value is None, use trend forecast.
  8. Clamp forecast to >= 0.

Applicability:
  - In short-lag origins where both this year's and last year's seasons are in the same phase,
    the multiplicative ratio directly captures the relative intensity (e.g., this year running at
    63% of last year's level).
  - This should outperform additive blending when the season tracks last year's shape at a different amplitude.

Deviation from parent:
  - Replaces the phase-adaptive additive blend with a multiplicative YoY ratio approach as the primary mechanism.
  - Retains the parent's trend fallback and phase-adaptive blend as secondary fallbacks.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_idx(history, target_date, tol_days=7):
    """Find the index label of the closest row in history to target_date within tol_days.
    Returns None if no row is within tolerance."""
    date_diffs = (history["date"] - target_date).abs()
    min_diff_idx = date_diffs.idxmin()
    min_diff = date_diffs.loc[min_diff_idx]
    if min_diff <= pd.Timedelta(days=tol_days):
        return min_diff_idx
    return None


def compute_trend(history, target_end_date):
    """Compute linear trend forecast from last min(6, n) observations, extrapolated to target_end_date."""
    n = len(history)
    last_obs_value = float(history["admissions"].iloc[-1])
    n_use = min(6, n)
    recent = history.iloc[-n_use:].reset_index(drop=True)

    if n_use < 3:
        return max(0.0, last_obs_value), 0.0

    y = recent["admissions"].values.astype(float)
    x = np.arange(n_use, dtype=float)

    x_mean = x.mean()
    y_mean = y.mean()
    Sxx = np.sum((x - x_mean) ** 2)
    Sxy = np.sum((x - x_mean) * (y - y_mean))

    if Sxx == 0:
        b = 0.0
        a = y_mean
    else:
        b = Sxy / Sxx
        a = y_mean - b * x_mean

    weeks_ahead = (target_end_date - recent["date"].iloc[-1]).days / 7.0
    trend_forecast = a + b * (n_use - 1 + weeks_ahead)
    trend_forecast = max(0.0, trend_forecast)
    return trend_forecast, b


def phase_adaptive_blend(
    history, target_end_date, swly_value, swly_idx, trend_forecast, this_year_slope
):
    """Parent's phase-adaptive additive blend as fallback when no valid YoY ratios exist."""
    last_obs_date = history["date"].iloc[-1]
    lag_days = (target_end_date - last_obs_date).days

    if lag_days > 60:
        return swly_value

    last_year_slope = None
    swly_date = target_end_date - pd.Timedelta(days=364)
    neighbor_mask = (history["date"] - swly_date).abs() <= pd.Timedelta(days=14)
    neighbor_mask.loc[swly_idx] = False
    neighbors = history[neighbor_mask]

    if len(neighbors) >= 1:
        neighbor_date_diffs = (neighbors["date"] - swly_date).abs()
        closest_neighbor_idx = neighbor_date_diffs.idxmin()
        neighbor_date = history.loc[closest_neighbor_idx, "date"]
        neighbor_value = float(history.loc[closest_neighbor_idx, "admissions"])
        weeks_between = abs((neighbor_date - swly_date).days) / 7.0

        if weeks_between > 0:
            if neighbor_date < swly_date:
                last_year_slope = (swly_value - neighbor_value) / weeks_between
            else:
                last_year_slope = (neighbor_value - swly_value) / weeks_between

    if last_year_slope is None or abs(last_year_slope) < 3 or abs(this_year_slope) < 3:
        swly_weight = 0.5
    elif np.sign(last_year_slope) == np.sign(this_year_slope):
        swly_weight = 0.6
    else:
        swly_weight = 0.4

    return swly_weight * swly_value + (1 - swly_weight) * trend_forecast


def main():
    # Read inputs
    history = pd.read_csv("./input/history.csv", parse_dates=["date"]).reset_index(
        drop=True
    )
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Ensure output directory exists
    os.makedirs("./working", exist_ok=True)

    n = len(history)
    last_obs_date = history["date"].iloc[-1]
    last_obs_value = float(history["admissions"].iloc[-1])

    # Step 1: Find SWLY value
    swly_date = target_end_date - pd.Timedelta(days=364)
    swly_idx = find_closest_idx(history, swly_date, tol_days=7)

    if swly_idx is not None:
        swly_value = float(history.loc[swly_idx, "admissions"])
    else:
        swly_value = None

    # Step 2: Compute trend forecast
    trend_forecast, this_year_slope = compute_trend(history, target_end_date)

    # Step 3: Compute YoY ratios from last 3 observations
    ratios = []
    if swly_value is not None:
        last_3 = history.iloc[-3:]
        for idx in last_3.index:
            obs_date = history.loc[idx, "date"]
            obs_value = float(history.loc[idx, "admissions"])
            counterpart_date = obs_date - pd.Timedelta(days=364)
            counterpart_idx = find_closest_idx(history, counterpart_date, tol_days=7)
            if counterpart_idx is not None:
                last_year_value = float(history.loc[counterpart_idx, "admissions"])
                if last_year_value > 0:
                    ratio = obs_value / last_year_value
                    ratios.append(ratio)

    # Step 4: Generate forecast
    lag_days = (target_end_date - last_obs_date).days

    if swly_value is None:
        # No SWLY available, use trend
        forecast = trend_forecast
    elif len(ratios) >= 1:
        # Valid ratios exist, use multiplicative YoY scaling
        avg_ratio = float(np.mean(ratios))
        forecast = swly_value * avg_ratio
    else:
        # No valid ratios, fall back
        if lag_days > 60:
            forecast = swly_value
        else:
            forecast = phase_adaptive_blend(
                history,
                target_end_date,
                swly_value,
                swly_idx,
                trend_forecast,
                this_year_slope,
            )

    # Step 5: Clamp to nonnegative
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
