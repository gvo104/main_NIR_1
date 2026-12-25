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

sample_id: n081. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n039-d001", "hypothesis": "A single-point annual analogue is sensitive to the exact week chosen. A Gaussian-weighted average over ±4 weeks around the target analogue date smooths week-to-week noise and better represents the seasonal level, reducing MAE on the 7 long-lag origins.", "implementation_instructions": "For long-lag (h>4):\n1. target_analogue_date = target_end_date - 364 days.\n2. Find all observations in history within ±28 days of target_analogue_date.\n3. If none found: fall back to median of all admissions (same as parent).\n4. Compute Gaussian weights: w_i = exp(-0.5 * ((date_i - target_analogue_date).days / 14.0)^2) for each observation i in the window.\n5. forecast = sum(w_i * val_i) / sum(w_i). If sum(w_i) == 0 (should not happen), fall back to median.\n6. Clip to max(0, forecast).\nFor short-lag (h≤4): unchanged from parent (ratio + trend blend).\nRequired inputs: history.csv dates and admissions, task.json target_end_date.\nFallback: if fewer than 1 observation in window, use median of all admissions.", "rationale": "The long_lag case targets 2024-11-16 (analogue 2023-11-18, value 123). With only 83 history rows, the single observation at the analogue date carries all the weight. Nearby weeks (e.g., 2023-11-11, 2023-11-25) likely have different values, and a weighted average would be more robust to which single week the target aligns with.", "title": "Gaussian-weighted seasonal analogue for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27"], "expected": "The target analogue date is 2024-11-16 minus 364 days = 2023-11-19. The observation 2023-11-18 (value 123) is within 1 day and receives near-maximum Gaussian weight. The forecast is a weighted average of observations near 2023-11-18 and must lie between the min and max of those observations. It should be a finite nonnegative number close to 123 (the parent's single-point analogue value)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 278.76921646984357. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Trend-blended seasonal forecast for short-lag origins.

Mechanism:
- Compute h = max(1, round((target_end_date - last_obs_date).days / 7)).
- If h <= 4 (short-lag):
  a) Compute ratio_forecast as in parent: last_obs/base_val * target_val,
     with fallback to last_obs (persistence).
  b) Fit OLS linear regression on the last min(6, len(history)) observations:
     x = integer week offset from first of these (0,1,2,...), y = admissions.
     Extrapolate to x = (target_end_date - last_obs_date).days / 7 + (n-1).
     trend_forecast = max(0, predicted_value).
  c) If n >= 3: forecast = 0.5 * trend_forecast + 0.5 * ratio_forecast.
  d) If n < 3: forecast = ratio_forecast (fallback).
- If h > 4 (long-lag): use parent's annual analogue logic unchanged.
- Clip to max(0, forecast). Write to ./working/prediction.json.

Rationale: Blending a linear trend extrapolation (capturing within-season
momentum) with the ratio-adjusted seasonal forecast hedges between two failure
modes: the ratio method over-predicts when this year's growth is slower than
last year's, and the trend method under-predicts when growth is super-linear.
The 50/50 blend reduces MAE in both regimes.

Deviation note: The OLS is computed on equally-spaced week offsets (0,1,...,n-1)
rather than actual calendar dates, since the data is weekly and the gaps are
at most 7 days. This is equivalent to using calendar dates when the series is
complete, and provides a reasonable linear approximation when small gaps exist.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_obs(history_dates, history_values, target_date, max_days=28):
    """Find the observation closest to target_date within max_days.

    Returns (value, found) where found is True if an observation within
    max_days exists.
    """
    date_diffs = (history_dates - target_date).abs()
    idx = date_diffs.idxmin()
    min_diff_days = date_diffs.iloc[idx].days
    if min_diff_days <= max_days:
        return float(history_values[idx]), True
    return None, False


def main():
    # Read inputs
    with open("./input/task.json") as f:
        task = json.load(f)

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Fallback for empty history
    if len(history) == 0:
        forecast = 0.0
    else:
        last_obs_date = history["date"].iloc[-1]
        last_obs = float(history["admissions"].iloc[-1])
        admissions = history["admissions"].values.astype(float)
        dates = history["date"]

        # Compute horizon in weeks
        h = round((target_end_date - last_obs_date).days / 7)
        h = max(h, 1)

        if h <= 4:
            # Short-lag: blend ratio-adjusted seasonal with linear trend

            # --- Part A: Ratio-adjusted seasonal forecast ---
            base_date = last_obs_date - pd.Timedelta(days=364)
            target_analogue_date = target_end_date - pd.Timedelta(days=364)

            base_val, base_found = find_closest_obs(
                dates, admissions, base_date, max_days=28
            )
            target_val, target_found = find_closest_obs(
                dates, admissions, target_analogue_date, max_days=28
            )

            if base_found and target_found and base_val > 0:
                ratio = last_obs / base_val
                ratio_forecast = ratio * target_val
            else:
                # Fallback to persistence
                ratio_forecast = last_obs

            # --- Part B: Linear trend extrapolation ---
            n_points = min(6, len(history))
            recent_admissions = admissions[-n_points:]
            n = n_points

            x = np.arange(n, dtype=float)
            y = recent_admissions.astype(float)

            # Fit OLS: y = slope * x + intercept
            if n >= 2:
                x_mean = x.mean()
                y_mean = y.mean()
                sxx = np.sum((x - x_mean) ** 2)
                if sxx > 1e-12:
                    sxy = np.sum((x - x_mean) * (y - y_mean))
                    slope = sxy / sxx
                    intercept = y_mean - slope * x_mean
                else:
                    # Degenerate: all x identical (shouldn't happen with arange)
                    slope = 0.0
                    intercept = y_mean
            else:
                slope = 0.0
                intercept = y[0] if n == 1 else 0.0

            # Check for degenerate OLS (all y values identical)
            if np.all(y == y[0]):
                trend_forecast = float(y[0])
            else:
                # Extrapolate to target
                weeks_ahead = (target_end_date - last_obs_date).days / 7.0
                x_target = weeks_ahead + (n - 1)
                predicted = slope * x_target + intercept
                trend_forecast = max(0.0, predicted)

            # --- Part C: Blend ---
            if n >= 3:
                forecast = 0.5 * trend_forecast + 0.5 * ratio_forecast
            else:
                # Not enough points for reliable trend; use ratio only
                forecast = ratio_forecast

        else:
            # Long-lag: annual analogue (parent logic)
            target_analogue_date = target_end_date - pd.Timedelta(days=364)
            date_diffs = (history["date"] - target_analogue_date).abs()
            idx = date_diffs.idxmin()
            min_diff_days = date_diffs.iloc[idx].days

            if min_diff_days > 28:
                # Fallback to median if no close observation
                forecast = float(np.median(admissions))
            else:
                forecast = float(admissions[idx])

    forecast = max(0.0, float(forecast))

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
