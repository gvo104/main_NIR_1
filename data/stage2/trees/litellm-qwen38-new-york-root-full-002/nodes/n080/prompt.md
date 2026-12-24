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

sample_id: n080. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n039-d000", "hypothesis": "The single-point ratio (last_obs/base_val) is high-variance when the last observation deviates from the recent trend. A 4-week mean ratio reduces this variance, lowering MAE on origins where the last week is atypical relative to the preceding weeks.", "implementation_instructions": "For short-lag (h≤4):\n1. Compute the 4-week window ending at last_obs_date: window_vals = admissions[-4:]. If len(history)<4, use all available.\n2. Compute the same 4 dates shifted back 364 days: window_base_dates = [d - 364d for d in window_dates].\n3. For each window_base_date, find the closest observation within 28 days (same find_closest_obs logic). If any is missing, fall back to the parent's single-point ratio.\n4. window_ratio = mean(window_vals) / mean(window_base_vals). If mean(window_base_vals) <= 0, fall back to single-point ratio.\n5. ratio_forecast = window_ratio * target_analogue_val (target_analogue_val found as in parent: closest obs to target_end_date - 364d within 28 days).\n6. Keep the OLS trend component (Part B) and the 50/50 blend (Part C) unchanged from parent.\nFor long-lag (h>4): unchanged from parent.\nFallback: if window base values are unavailable or zero, use parent's single-point ratio. Clip to max(0, forecast).", "rationale": "In the short_lag case, the last observation (55 on 2024-11-09) is 3.7× the mean of the three preceding weeks (5, 7, 15 → mean 9). The single-point ratio 55/88=0.625 over-weights this spike; a 4-week window mean (20.5) would give a more stable intensity estimate.", "title": "Windowed ratio for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "The 4-week window mean (2024-10-19:5, 2024-10-26:7, 2024-11-02:15, 2024-11-09:55) is 20.5, which is less than the single-point value 55. Therefore the windowed ratio forecast component is less than the parent's single-point ratio forecast of 55/88*178=111.25, and the final blended forecast is correspondingly lower than the parent's output on this case."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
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
