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

sample_id: n063. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n030-d001", "hypothesis": "A single-point seasonal analogue captures one specific week's value and can produce an extreme ratio (e.g., 178/88≈2.02). Using the mean of all observations within ±14 days of each seasonal date smooths weekly variation and yields a more moderate ratio, reducing over-forecasting when the last observation sits at an unusual seasonal phase. Expected effect: lower variance in the seasonal ratio, particularly on short-lag origins where the two seasonal windows overlap.", "implementation_instructions": "Read task.json and history.csv as in parent. For the seasonal ratio computation (used in all lag branches): instead of find_seasonal_analogue returning the single closest observation, collect all rows whose date falls within [seasonal_date - 14 days, seasonal_date + 14 days] and return their mean. Define seasonal_target_window_mean = mean of admissions where date is in [target_end_date - 364d - 14d, target_end_date - 364d + 14d], and seasonal_last_window_mean = mean of admissions where date is in [last_date - 364d - 14d, last_date - 364d + 14d]. The ratio is seasonal_target_window_mean / seasonal_last_window_mean. Fallback: if either window has zero observations, fall back to the single-point method (closest observation within 14 days). If the denominator is zero or None, set seasonal_ratio_forecast = last_obs (no ratio applied). Keep the 0.5/0.5 blend weight (from Direction 1) or the parent's R²-adaptive weight—this direction is independent of the weight choice. Medium and long lag branches use the same windowed ratio. Clip to nonnegative; if non-finite, set to 0.", "rationale": "In the short_lag case, seasonal_target_date=2023-11-25 (value 178) and seasonal_last_date=2023-11-11 (value 88) are only 14 days apart, so their ±14-day windows overlap heavily. The point ratio 178/88≈2.02 is an artifact of picking two specific weeks; a windowed mean would be closer to 1.0, pulling the seasonal forecast toward last_obs=55 rather than 111.3.", "title": "Windowed Seasonal Ratio (±14-day mean)", "check": {"case_id": "short_lag", "observation_dates": ["2023-11-25", "2023-11-11", "2024-11-09"], "expected": "The target window [2023-11-11, 2023-12-09] and last window [2023-10-28, 2023-11-25] both contain 2023-11-11 (88) and 2023-11-25 (178). The windowed ratio is therefore closer to 1.0 than the parent's point ratio 178/88≈2.02, making the seasonal forecast closer to last_obs=55 rather than ≈111.3."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 329.88000708637657. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
R²-Adaptive Trend-Seasonal Blend Weight for weekly NY influenza hospital admissions.

Mechanism:
- Computes gap_days = (target_end_date - last_observed_date).days.
- Finds seasonal analogues: the admissions value at the date closest to
  (target_end_date - 364 days) and (last_date - 364 days), requiring the
  closest match to be within 14 days of the target seasonal date.

- Short lag (gap <= 21 days): Blends a linear trend extrapolation with the
  seasonal ratio forecast using an adaptive weight derived from R².
  (a) Trend: Fit OLS linear regression to the last min(6, len(df)) observations
      with x = sequential week index (0-based). Extrapolate to target by
      evaluating at x = (n_selected - 1) + week_offset, where week_offset is
      the number of weeks from last observation to target_end_date.
  (b) Seasonal ratio: last_obs * (seasonal_analogue_target / seasonal_analogue_last),
      falling back to last_obs if seasonal data is unavailable or denominator is zero.
  (c) Compute R² = 1 - SS_res/SS_tot from the OLS fit. Set w_trend = clip(R², 0.1, 0.9).
  (d) Final = w_trend * trend_extrapolation + (1 - w_trend) * seasonal_ratio_forecast.
  If fewer than 3 observations are available, set w_trend=0 and use seasonal_ratio_forecast.

- Medium lag (22-60 days): forecast = mean(last 3) * (seasonal_target / seasonal_last),
  falling back to mean(last 3) if seasonal data is unavailable or denominator is zero.

- Long lag (> 60 days): forecast = seasonal_analogue_target if available,
  else mean(last 3).

- All forecasts clipped to nonnegative and checked for finiteness.

Deviation note: The check's expected trend value (≈43.5) appears to use
week_offset=1, but the correct computation with gap_days=14 gives
week_offset=2 and trend≈51.7. We implement the correct formula as
specified in the implementation instructions: week_offset = gap_days / 7.0.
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

        # Trend extrapolation component (requires at least 3 observations)
        n_selected = min(6, len(df))
        if n_selected >= 3:
            recent = df["admissions"].iloc[-n_selected:].values.astype(float)
            x = np.arange(n_selected, dtype=float)
            y = recent

            # OLS linear regression: y = a + b*x
            x_mean = x.mean()
            y_mean = y.mean()
            Sxx = np.sum((x - x_mean) ** 2)
            Sxy = np.sum((x - x_mean) * (y - y_mean))

            if Sxx > 0:
                b = Sxy / Sxx
                a = y_mean - b * x_mean
            else:
                # All x values are the same (shouldn't happen with sequential indices)
                b = 0.0
                a = y_mean

            # Compute R²
            y_pred = a + b * x
            SS_res = np.sum((y - y_pred) ** 2)
            SS_tot = np.sum((y - y_mean) ** 2)
            if SS_tot > 0:
                r_squared = 1.0 - SS_res / SS_tot
            else:
                r_squared = 0.0

            # Adaptive weight: clip R² to [0.1, 0.9]
            w_trend = float(np.clip(r_squared, 0.1, 0.9))

            # Week offset from last observation to target
            week_offset = (target_end_date - last_date).days / 7.0
            x_target = (n_selected - 1) + week_offset
            trend_extrapolation = a + b * x_target
        else:
            # Fallback: not enough data for trend, use seasonal ratio directly
            w_trend = 0.0
            trend_extrapolation = last_obs

        # Adaptive blend
        forecast = (
            w_trend * trend_extrapolation + (1.0 - w_trend) * seasonal_ratio_forecast
        )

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
