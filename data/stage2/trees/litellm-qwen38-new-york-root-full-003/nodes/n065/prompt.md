# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly New York influenza hospital admissions.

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
- 2022-10-01,28
- 2022-10-08,38
- 2022-10-15,48
- 2024-04-13,366
- 2024-04-20,217
- 2024-04-27,163

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n065. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n031-d001", "hypothesis": "Holt's method provides an adaptive level+trend estimate where the trend term evolves with the data, naturally handling exponential growth/decay phases of epidemics without the constant-slope assumption of OLS or Theil-Sen. With alpha=0.5 and beta=0.1, the level tracks recent values closely while the trend adapts gradually, giving a forecast that reflects both current level and accelerating/decelerating momentum.", "implementation_instructions": "1. Read task.json and history.csv as in parent. 2. Compute gap_days and seasonal analogues as in parent. 3. For gap <= 21: (a) Holt's method: take last min(8, len(df)) observations. Initialize L_0 = y_0, T_0 = y_1 - y_0 (or 0 if n<2). For t=1..n-1: L_t = alpha*y_t + (1-alpha)*(L_{t-1}+T_{t-1}), T_t = beta*(L_t - L_{t-1}) + (1-beta)*T_{t-1}, with alpha=0.5, beta=0.1. Forecast = L_{n-1} + h*T_{n-1} where h = gap_days/7.0. (b) Seasonal ratio: last_obs * (seasonal_target / seasonal_last), fallback to last_obs. (c) forecast = 0.5 * holt_forecast + 0.5 * seasonal_ratio. If fewer than 3 observations, use seasonal_ratio directly. If Holt forecast is negative, clip to 0 before blending. 4. For gap 22-60: mean(last 3) * seasonal_ratio (same as parent). 5. For gap > 60: seasonal_analogue_target if available, else mean(last 3) (same as parent). 6. Clip final to max(0, forecast), ensure finite. Write to prediction.json.", "rationale": "The parent's Theil-Sen (and the prior OLS) both assume a constant linear rate of change over the window. Flu admissions in the short_lag case show values 7, 0, 5, 7, 15, 55 — an accelerating pattern where the slope is increasing, not constant. A linear model underestimates the next step when acceleration is present and overestimates when deceleration begins.", "title": "Holt exponential smoothing with seasonal ratio blend", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-20", "2024-04-27", "2023-11-18"], "expected": "forecast equals 123, the seasonal analogue value at 2023-11-18 (target_end_date 2024-11-16 minus 364 days), confirming the long-lag branch correctly retrieves and uses the seasonal analogue"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 362.47505894108747. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Theil-Sen Robust Trend with Seasonal Ratio forecasting for weekly NY influenza hospital admissions.

Mechanism:
- Computes gap_days = (target_end_date - last_observed_date).days.
- Finds seasonal analogues: the admissions value at the date closest to
  (target_end_date - 364 days) and (last_date - 364 days), requiring the
  closest match to be within 14 days of the target seasonal date.

- Short lag (gap <= 21 days): Blends a Theil-Sen robust trend extrapolation
  with the seasonal ratio forecast at equal weight (0.5 each).
  (a) Trend: Compute Theil-Sen estimator (median of all pairwise slopes) on the
      last min(8, len(df)) observations with x = sequential week index (0-based).
      Extrapolate to target by evaluating at x = (n_selected - 1) + week_offset,
      where week_offset = gap_days / 7.0.
  (b) Seasonal ratio: last_obs * (seasonal_analogue_target / seasonal_analogue_last),
      falling back to last_obs if seasonal data is unavailable or denominator is zero.
  (c) Final = 0.5 * trend_extrapolation + 0.5 * seasonal_ratio_forecast.
  If fewer than 3 observations are available, use seasonal_ratio_forecast directly.

- Medium lag (22-60 days): forecast = mean(last 3) * (seasonal_target / seasonal_last),
  falling back to mean(last 3) if seasonal data is unavailable or denominator is zero.

- Long lag (> 60 days): forecast = seasonal_analogue_target if available,
  else mean(last 3).

- All forecasts clipped to nonnegative and checked for finiteness.

Deviation from check example: The check example uses 6 observations and x=6 for
the extrapolation point, but the implementation instructions specify n=min(8, len(df))
and x_target = (n-1) + week_offset. With the check's gap of 14 days, week_offset=2.0,
and n=8, x_target=9. We implement the formula as stated in the instructions.
The Theil-Sen estimator provides robustness to outliers in the recent window,
reducing over-extrapolation when a single spike inflates the OLS slope.
"""

import json
import os
import numpy as np
import pandas as pd


def find_seasonal_analogue(df, target_date, tolerance_days=14):
    """Find the admissions value at the date in df closest to target_date.
    Returns None if no observation within tolerance_days of target_date."""
    diffs = (df["date"] - target_date).abs()
    min_diff = diffs.min()
    if min_diff > pd.Timedelta(days=tolerance_days):
        return None
    idx = diffs.idxmin()
    return float(df["admissions"].iloc[idx])


def theil_sen_slope_intercept(x, y):
    """Compute Theil-Sen slope and intercept.

    slope = median of all pairwise slopes (y_j - y_i) / (x_j - x_i) for i < j
    intercept = median of (y_i - slope * x_i) for i = 0..n-1
    """
    n = len(x)
    slopes = []
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[j] - x[i]
            if dx != 0:
                slopes.append((y[j] - y[i]) / dx)

    if not slopes:
        return 0.0, float(np.median(y))

    slope = float(np.median(slopes))
    intercepts = y - slope * x
    intercept = float(np.median(intercepts))
    return slope, intercept


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    last_date = df["date"].iloc[-1]
    gap_days = (target_end_date - last_date).days

    # Compute seasonal analogue dates (52 weeks = 364 days)
    seasonal_target_date = target_end_date - pd.Timedelta(days=364)
    seasonal_last_date = last_date - pd.Timedelta(days=364)

    # Find seasonal analogues with 14-day tolerance
    seasonal_analogue_target = find_seasonal_analogue(df, seasonal_target_date)
    seasonal_analogue_last = find_seasonal_analogue(df, seasonal_last_date)

    # Determine if seasonal ratio is usable
    seasonal_usable = (
        seasonal_analogue_target is not None
        and seasonal_analogue_last is not None
        and seasonal_analogue_last > 0
    )

    if gap_days <= 21:
        last_obs = float(df["admissions"].iloc[-1])

        # Seasonal ratio component
        if seasonal_usable:
            ratio = seasonal_analogue_target / seasonal_analogue_last
            seasonal_ratio_forecast = last_obs * ratio
        else:
            seasonal_ratio_forecast = last_obs

        # Trend extrapolation component using Theil-Sen (requires at least 3 observations)
        n_selected = min(8, len(df))
        if n_selected >= 3:
            recent = df["admissions"].iloc[-n_selected:].values.astype(float)
            x = np.arange(n_selected, dtype=float)
            y = recent

            slope, intercept = theil_sen_slope_intercept(x, y)

            # Week offset from last observation to target
            week_offset = gap_days / 7.0
            x_target = (n_selected - 1) + week_offset
            trend_extrapolation = intercept + slope * x_target
        else:
            # Fallback: use seasonal_ratio_forecast directly
            trend_extrapolation = None

        if trend_extrapolation is not None:
            # Blend
            forecast = 0.5 * trend_extrapolation + 0.5 * seasonal_ratio_forecast
        else:
            forecast = seasonal_ratio_forecast

    elif gap_days <= 60:
        n = min(3, len(df))
        recent_mean = float(df["admissions"].iloc[-n:].mean())
        if seasonal_usable:
            ratio = seasonal_analogue_target / seasonal_analogue_last
            forecast = recent_mean * ratio
        else:
            forecast = recent_mean
    else:
        if seasonal_analogue_target is not None:
            forecast = seasonal_analogue_target
        else:
            n = min(3, len(df))
            forecast = float(df["admissions"].iloc[-n:].mean())

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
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
