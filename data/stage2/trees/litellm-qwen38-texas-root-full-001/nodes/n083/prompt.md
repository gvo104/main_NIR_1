# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Texas influenza hospital admissions.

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
- 2022-10-01,129
- 2022-10-08,225
- 2022-10-15,311
- 2024-04-13,208
- 2024-04-20,190
- 2024-04-27,150

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n083. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n040-d001", "hypothesis": "Replacing the single last observation with the mean of the last two observations reduces forecast variance from weekly noise. The 2-week window is short enough to track seasonal trends while smoothing out single-week spikes. Expected benefit when the most recent week is an outlier relative to the recent trajectory.", "implementation_instructions": "Read task.json for target_end_date; read history.csv sorted by date. If empty, predict 0. Compute current_level = mean of last 2 observations (or last 1 if only 1 row available). Compute target_last_year = target_end_date - 364 days; find seasonal_target via exact or ±7-day match. Compute recent_last_year = last_observed_date - 364 days; find seasonal_recent via exact or ±7-day match. If both seasonal_target and seasonal_recent are not None: forecast = current_level + (seasonal_target - seasonal_recent). Elif seasonal_target is not None: forecast = seasonal_target. Else: forecast = last_obs. Clamp to max(0, forecast), ensure finite. Write to ./working/prediction.json.", "rationale": "Weekly flu admissions are noisy: the short_lag recent rows show 2, 79, 46, 63, 95, 182. The last value (182) is the series maximum and may overstate the current level. A 2-week average (138.5) provides a more stable base for the seasonal offset, reducing sensitivity to single-week anomalies.", "title": "Two-week averaged additive seasonal offset", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2023-11-25"], "expected": "current_level = (182+95)/2 = 138.5; forecast = 138.5 + (534-427) = 245.5"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 418.3272727272727. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Season-ratio scaled seasonal naive for weekly Texas influenza hospital admissions.

Mechanism:
  1. Read task.json for target_end_date; read history.csv, sort by date.
  2. Compute target_last_year = target_end_date - 364 days (exactly 52 weeks).
     Find seasonal_target via exact or ±7-day match in history.
  3. Compute recent_last_year = last_observed_date - 364 days.
     Find seasonal_recent via exact or ±7-day match in history.
  4. Compute target_lag_days = (target_end_date - last_observed_date).days.
  5. If target_lag_days <= 42 AND seasonal_recent is not None AND seasonal_target is not None:
       forecast = last_obs + (seasonal_target - seasonal_recent)  [additive offset]
  6. Elif target_lag_days > 42 AND seasonal_target is not None AND seasonal_recent is not None
     AND seasonal_recent > 0:
       ratio = last_obs / seasonal_recent, clamped to [0.2, 5.0]
       forecast = seasonal_target * ratio  [ratio-scaled seasonal naive]
  7. Elif seasonal_target is not None: forecast = seasonal_target.
  8. Else: forecast = last_obs.
  9. If history empty, forecast = 0.
  10. Clamp to max(0, forecast), ensure finite.

Rationale:
  The parent (additive seasonal offset, MAE 399.43) uses additive offset for short
  lags (≤42 days) and pure seasonal naive for long lags (>42 days). For long-lag
  origins (7 of 35), the last observed value may indicate a different seasonal level
  than last year. The ratio scaling captures this: if the current season is running
  higher (or lower) than last year at the same calendar point, we scale the seasonal
  target accordingly. The ratio is clamped to [0.2, 5.0] to prevent extreme scaling
  when seasonal_recent is very small.

Control input trace:
  target_end_date = 2024-11-16
  last_observed_date = 2024-04-27, last_observed_value = 150
  target_lag_days = (2024-11-16 - 2024-04-27).days = 203
  target_last_year = 2024-11-16 - 364 days = 2023-11-18 → seasonal_target = 373
  recent_last_year = 2024-04-27 - 364 days = 2023-04-29 → seasonal_recent = 110
  Since 203 > 42 and seasonal_recent = 110 > 0:
    ratio = 150 / 110 ≈ 1.3636 (within [0.2, 5.0])
    forecast = 373 * 1.3636 ≈ 508.6
"""

import json
import math
import os

import pandas as pd


def find_closest_value(df, target_date, max_days=7):
    """Find the admissions value for target_date (exact match or closest within ±max_days).

    Returns None if no row is within the tolerance.
    """
    # Exact match
    mask_exact = df["date"] == target_date
    if mask_exact.any():
        return float(df.loc[mask_exact, "admissions"].iloc[0])

    # Closest within ±max_days
    diff = (df["date"] - target_date).abs()
    mask_close = diff <= pd.Timedelta(days=max_days)
    if mask_close.any():
        idx_close = diff[mask_close].idxmin()
        return float(df.loc[idx_close, "admissions"])

    return None


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_observed_date = df.iloc[-1]["date"]
        last_observed_value = float(df.iloc[-1]["admissions"])

        # Step 2: Compute target_last_year = target_end_date - 364 days
        target_last_year = target_end_date - pd.Timedelta(days=364)
        seasonal_target = find_closest_value(df, target_last_year)

        # Step 3: Compute recent_last_year = last_observed_date - 364 days
        recent_last_year = last_observed_date - pd.Timedelta(days=364)
        seasonal_recent = find_closest_value(df, recent_last_year)

        # Step 4: Compute target_lag_days
        target_lag_days = (target_end_date - last_observed_date).days

        # Steps 5-8: Main logic
        if (
            target_lag_days <= 42
            and seasonal_recent is not None
            and seasonal_target is not None
        ):
            # Additive seasonal offset: adjust last observed by last year's seasonal change
            prediction = last_observed_value + (seasonal_target - seasonal_recent)
        elif (
            target_lag_days > 42
            and seasonal_target is not None
            and seasonal_recent is not None
            and seasonal_recent > 0
        ):
            # Ratio-scaled seasonal naive for long lags
            ratio = last_observed_value / seasonal_recent
            ratio = max(0.2, min(5.0, ratio))
            prediction = seasonal_target * ratio
        elif seasonal_target is not None:
            # Seasonal naive fallback
            prediction = seasonal_target
        else:
            # Last resort: use last observed value
            prediction = last_observed_value

    # Safety: ensure finite and nonnegative
    if not math.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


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
