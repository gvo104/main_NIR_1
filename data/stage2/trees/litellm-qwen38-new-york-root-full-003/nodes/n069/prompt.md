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

sample_id: n069. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n033-d001", "hypothesis": "When the epidemic is in a clear growth or decline phase, a linear trend fitted to the last 4 observations and extrapolated to the target date captures the current trajectory more accurately than the seasonal ratio, which assumes last year's phase repeats exactly. Expected benefit: better calibration during rapid growth or decline phases.", "implementation_instructions": "For short lag (gap <= 21 days): 1) Take the last min(4, n) observations. Assign x = 0, 1, ..., k-1 (weeks). Fit linear regression y = intercept + slope*x. 2) Compute x_target = (target_end_date - date_of_first_fitted_obs).days / 7. 3) forecast = intercept + slope * x_target. 4) Clip to nonnegative. Fallback: if fewer than 3 observations available or forecast is non-finite, use last_obs. Use the same medium-lag and long-lag logic as parent unchanged. Required inputs: history.csv (date, admissions), task.json (target_end_date).", "rationale": "In the check case, the last 4 values [5, 7, 15, 55] show strong acceleration (slope ≈ 15.8/week). A trend extrapolation to the target (~76) reflects the active growth trajectory, whereas the parent's seasonal ratio forecast (~111) may over-predict if this year's peak is earlier or lower than last year's.", "title": "Trend Extrapolation Short Lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "Positive slope (growth phase, slope≈15.8); forecast ≈ 76, positive and finite, greater than last_obs of 55; computed via trend path (not fallback)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 331.4400697301159. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Peak-Ratio Scaled Seasonal Analogue for Long Lag forecasting for weekly NY influenza hospital admissions.

Mechanism:
- Computes gap_days = (target_end_date - last_observed_date).days.
- Short lag (gap <= 21 days): forecast = last_obs * (seasonal_target / seasonal_last),
  falling back to last_obs if seasonal data is unavailable or denominator is zero.
- Medium lag (22-60 days): forecast = mean(last 3) * (seasonal_target / seasonal_last),
  falling back to mean(last 3) if seasonal data is unavailable or denominator is zero.
- Long lag (> 60 days):
  a. Define current season: from the most recent October 1 on or before the last
     observation date through the last observation date.
     Compute this_season_peak = max admissions in current season.
  b. Define previous season: from the prior October 1 through the prior May 31.
     Compute last_season_peak = max admissions in previous season.
  c. seasonal_target_date = target_end_date - 364 days.
     Find seasonal_target_value via nearest observation within 14-day tolerance.
  d. If last_season_peak > 0 and seasonal_target_value is not None:
     forecast = seasonal_target_value * (this_season_peak / last_season_peak)
  e. Fallback 1: if last_season_peak is 0 or not found (no previous season data),
     use multi-year mean: for offsets [364, 728, 1092], find nearest observation
     to target_end_date - offset within 14-day tolerance, take mean of found values.
  f. Fallback 2: if no seasonal values found at all, use mean of last 3 observations.
- All forecasts clipped to nonnegative and checked for finiteness.

Applicability: Covers all gap regimes from 14 to 203+ days. The peak-ratio scaling
for long lag captures inter-season epidemic magnitude differences, which is the
dominant factor at 161-203 day horizons where the current season's intensity
may differ substantially from last year's.

Deviation from parent: The parent used a simple multi-year mean for long lag.
This implementation scales last year's target-week value by the ratio of this
season's peak to last season's peak, which better reflects overall season intensity.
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
        # Long lag: Peak-Ratio Scaled Seasonal Analogue
        # Step a: Define current season
        # Most recent October 1 on or before last_date
        year = last_date.year
        oct1 = pd.Timestamp(year=year, month=10, day=1)
        if last_date < oct1:
            oct1 = pd.Timestamp(year=year - 1, month=10, day=1)

        # Current season: from oct1 through last_date
        current_season_mask = (df["date"] >= oct1) & (df["date"] <= last_date)
        current_season = df[current_season_mask]

        if len(current_season) > 0:
            this_season_peak = float(current_season["admissions"].max())
        else:
            this_season_peak = 0.0

        # Step b: Define previous season
        # Prior October 1 through prior May 31
        prev_season_start = oct1 - pd.DateOffset(years=1)
        prev_season_end = pd.Timestamp(year=oct1.year, month=5, day=31)

        prev_season_mask = (df["date"] >= prev_season_start) & (
            df["date"] <= prev_season_end
        )
        prev_season = df[prev_season_mask]

        if len(prev_season) > 0:
            last_season_peak = float(prev_season["admissions"].max())
        else:
            last_season_peak = 0.0

        # Step c: Find seasonal target value
        seasonal_target_date = target_end_date - pd.Timedelta(days=364)
        seasonal_target_value = find_seasonal_analogue(df, seasonal_target_date)

        # Step d: Main mechanism
        if last_season_peak > 0 and seasonal_target_value is not None:
            forecast = seasonal_target_value * (this_season_peak / last_season_peak)
        else:
            # Fallback 1: Multi-year mean
            values = []
            for offset in [364, 728, 1092]:
                seasonal_date = target_end_date - pd.Timedelta(days=offset)
                val = find_seasonal_analogue(df, seasonal_date)
                if val is not None:
                    values.append(val)
            if len(values) > 0:
                forecast = float(np.mean(values))
            else:
                # Fallback 2: Mean of last 3 observations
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
