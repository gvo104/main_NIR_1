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

sample_id: n039. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n018-d001", "hypothesis": "Blending a linear trend extrapolation (capturing within-season momentum) with the ratio-adjusted seasonal forecast hedges between two failure modes: the ratio method over-predicts when this year's growth is slower than last year's, and the trend method under-predicts when growth is super-linear. The 50/50 blend reduces MAE in both regimes.", "implementation_instructions": "1. Read history.csv and task.json. 2. Compute h; if h<=4: a) Compute ratio_forecast as in parent (last_obs/base_val * target_val, with fallback to last_obs). b) Fit OLS linear regression on the last min(6, len(history)) observations: x = integer week offset from first of these (0,1,2,...), y = admissions. Extrapolate to x = (target_end_date - last_obs_date).days / 7 + (n-1) where n is the number of points used. trend_forecast = max(0, predicted_value). c) If n >= 3: forecast = 0.5 * trend_forecast + 0.5 * ratio_forecast. d) If n < 3: forecast = ratio_forecast (fallback). 3. If h > 4: use parent's long-lag logic unchanged. 4. Clip to max(0, forecast). 5. Write to ./working/prediction.json. Required inputs: history.csv, task.json. Fallback: if OLS is degenerate (all y values identical), set trend_forecast = that constant; if ratio_forecast fell back to persistence, blend is 0.5*trend + 0.5*last_obs.", "rationale": "The short_lag recent observations (7, 0, 5, 7, 15, 55) show strong upward momentum. The parent's ratio method assumes last year's 2-week growth factor (178/88 ≈ 2.02x) applies this year, while a linear trend on the last 3 points (7→15→55) extrapolates to ~98 in 2 weeks. The true value likely falls between these estimates.", "title": "Trend-blended seasonal forecast for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "Forecast equals 0.5 * trend_extrap + 0.5 * 111.25 where trend_extrap is the OLS linear extrapolation from the last 6 obs (7,0,5,7,15,55) projected 2 weeks beyond 2024-11-09; the result should be between the pure trend value and 111.25"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 334.0398536576485. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Ratio-adjusted seasonal forecast for short-lag origins.

Mechanism:
- Compute h = max(1, round((target_end_date - last_obs_date).days / 7)).
- If h <= 4 (short-lag):
  a) base_date = last_obs_date - 364 days. Find the observation with date
     closest to base_date within 28 days; call its value base_val.
  b) target_analogue_date = target_end_date - 364 days. Find the observation
     with date closest to target_analogue_date within 28 days; call its value target_val.
  c) If base_val > 0 and both observations found: ratio = last_obs / base_val;
     forecast = ratio * target_val.
  d) Fallback: if base_val is 0, or either observation is not found within
     28 days, use persistence (forecast = last_obs).
- If h > 4 (long-lag): use the parent's annual analogue logic (closest obs to
  target_end_date - 364 days; fallback to median if none within 28 days).
- Clip forecast to max(0, forecast). Write to ./working/prediction.json.

Rationale: For short-lag origins, the ratio of the last observation to its
52-week-prior value captures the year-to-year intensity shift. Applying this
ratio to the target's 52-week-prior value incorporates both recent level and
seasonal shape, reducing MAE when the current season's intensity differs from
last year but follows a similar trajectory.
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
            # Short-lag: ratio-adjusted seasonal forecast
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
                forecast = ratio * target_val
            else:
                # Fallback to persistence
                forecast = last_obs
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
