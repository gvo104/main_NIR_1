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

sample_id: n033. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n015-d001", "hypothesis": "Scaling last year's target-week value by the ratio of this season's peak to last season's peak better captures inter-season epidemic magnitude differences than a simple mean of available year values, because the peak ratio reflects overall season intensity which is the dominant factor at 161-203 day horizons.", "implementation_instructions": "1. Read history.csv and task.json. 2. Compute gap_days. If gap_days > 60 (long lag): a) Define current_season_mask: dates from the most recent October 1 on or before the last observation date through the last observation date. Compute this_season_peak = max admissions in current season. b) Define previous_season_mask: dates from the prior October 1 through the prior May 31 (i.e., the season immediately before the current one). Compute last_season_peak = max admissions in previous season. c) Compute seasonal_target_date = target_end_date - 364 days. Find seasonal_target_value via nearest observation within 14-day tolerance. d) If last_season_peak > 0 and seasonal_target_value is not None: forecast = seasonal_target_value * (this_season_peak / last_season_peak). e) Fallback 1: if last_season_peak is 0 or not found (no previous season data), use parent's multi-year mean: for offsets [364, 728, 1092], find nearest observation to target_end_date - offset within 14-day tolerance, take mean of found values. f) Fallback 2: if no seasonal values found at all, use mean of last 3 observations. 3. If gap_days <= 60: use parent's short/medium lag logic unchanged. 4. Clip to nonnegative, ensure finite.", "rationale": "In the long_lag fixed input, the current season's peak is 411 (2024-04-06) while last year's target-week value is only 123 (2023-11-18). The parent's multi-year mean would yield a value near 123 if only one prior year is available, ignoring that this season may be substantially stronger or weaker than last year based on observed peaks.", "title": "Peak-Ratio Scaled Seasonal Analogue for Long Lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-06", "2024-04-27", "2023-11-18"], "expected": "Forecast equals 123 (value at 2023-11-18) multiplied by (411 / last_season_peak), where last_season_peak is the maximum admissions value in the history for dates between 2022-10-01 and 2023-05-31."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 345.2255679433629. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Multi-Year Seasonal Average for Long Lag forecasting for weekly NY influenza hospital admissions.

Mechanism:
- Computes gap_days = (target_end_date - last_observed_date).days.
- Short lag (gap <= 21 days): forecast = last_obs * (seasonal_target / seasonal_last),
  falling back to last_obs if seasonal data is unavailable or denominator is zero.
- Medium lag (22-60 days): forecast = mean(last 3) * (seasonal_target / seasonal_last),
  falling back to mean(last 3) if seasonal data is unavailable or denominator is zero.
- Long lag (> 60 days): For each offset in [364, 728, 1092] days, compute
  seasonal_date = target_end_date - offset. Find the observation in df closest to
  seasonal_date within 14-day tolerance. Collect all non-None values found.
  If at least one value found: forecast = mean of all found values.
  If no values found: fallback to mean of last 3 observations.
- All forecasts clipped to nonnegative and checked for finiteness.

Applicability: Covers all gap regimes from 14 to 203+ days. The multi-year
seasonal average for long lag reduces variance by averaging across available
years of evidence, which is the dominant signal at 161-203 day horizons.

Deviation from parent: The parent used only the single most recent year's
analogue (offset 364) for the long-lag case. This implementation averages
across all available year offsets [364, 728, 1092] to reduce variance.
"""

import json
import os
import pandas as pd
import numpy as np


def find_seasonal_analogue(df, target_date, tolerance_days=14):
    """Find the admissions value at the date in df closest to target_date.
    Returns None if no observation within tolerance_days of target_date."""
    if len(df) == 0:
        return None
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

    # Fallback for zero observations
    if len(df) == 0:
        forecast = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": forecast}, f)
        return

    last_date = df["date"].iloc[-1]
    gap_days = (target_end_date - last_date).days

    if gap_days > 60:
        # Multi-year seasonal average for long lag
        values = []
        for offset in [364, 728, 1092]:
            seasonal_date = target_end_date - pd.Timedelta(days=offset)
            val = find_seasonal_analogue(df, seasonal_date)
            if val is not None:
                values.append(val)
        if len(values) > 0:
            forecast = float(np.mean(values))
        else:
            n = min(3, len(df))
            forecast = float(df["admissions"].iloc[-n:].mean())
    else:
        # Short and medium lag: seasonal ratio adjustment (parent logic unchanged)
        seasonal_target_date = target_end_date - pd.Timedelta(days=364)
        seasonal_last_date = last_date - pd.Timedelta(days=364)

        seasonal_analogue_target = find_seasonal_analogue(df, seasonal_target_date)
        seasonal_analogue_last = find_seasonal_analogue(df, seasonal_last_date)

        seasonal_usable = (
            seasonal_analogue_target is not None
            and seasonal_analogue_last is not None
            and seasonal_analogue_last > 0
        )

        if gap_days <= 21:
            last_obs = float(df["admissions"].iloc[-1])
            if seasonal_usable:
                ratio = seasonal_analogue_target / seasonal_analogue_last
                forecast = last_obs * ratio
            else:
                forecast = last_obs
        else:  # 22 <= gap_days <= 60
            n = min(3, len(df))
            recent_mean = float(df["admissions"].iloc[-n:].mean())
            if seasonal_usable:
                ratio = seasonal_analogue_target / seasonal_analogue_last
                forecast = recent_mean * ratio
            else:
                forecast = recent_mean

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
