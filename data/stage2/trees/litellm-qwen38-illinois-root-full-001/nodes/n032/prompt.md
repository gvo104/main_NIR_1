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

sample_id: n032. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n015-d000", "hypothesis": "The parent's additive blend discards the relative intensity signal: this year's season is running at a consistent fraction of last year's. A multiplicative ratio (this_year/last_year at matching weeks) directly captures this and should reduce error when the season tracks last year's shape at a different amplitude. Expected effect: lower MAE on short-lag origins where both seasons are in the same phase.", "implementation_instructions": "1. Compute swly_date = target_end_date - 364 days. Find closest history row within ±7 days as swly_value.\n2. For each of the last 3 observations in history, compute its SWLY counterpart (date - 364 days) and find the closest history row within ±7 days.\n3. For each pair where both values exist and last_year_value > 0, compute ratio = this_year_value / last_year_value.\n4. If at least 1 valid ratio exists: avg_ratio = mean(ratios). forecast = swly_value * avg_ratio.\n5. If no valid ratios (all last_year values are 0 or missing): fall back to the parent's phase-adaptive additive blend.\n6. For long-lag origins (lag > 60 days): apply the same ratio logic if SWLY counterparts of recent weeks exist; otherwise use swly_value directly.\n7. Clamp forecast to >= 0. Required inputs: history.csv, task.json. Fallback: if swly_value is None, use trend forecast as in parent.", "rationale": "In the short_lag case, 2024-11-09 has 34 admissions while 2023-11-11 (same week last year) has 54, giving a ratio of ~0.63. The parent's additive blend (0.6*102 + 0.4*47 ≈ 80) does not exploit this direct YoY scaling. A multiplicative approach (102 * 0.63 ≈ 64) uses the observed tracking ratio directly.", "title": "Multiplicative Seasonal Ratio (YoY Scaling)", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "At least one valid YoY ratio is computed (34/54 from 2024-11-09 vs 2023-11-11). The forecast equals swly_value (102) multiplied by the average ratio, yielding a value in [50, 80] since the observed ratio is ~0.63 and likely similar ratios exist for the other two weeks."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 233.05137414965986. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Phase-Adaptive SWLY/Trend Blend Weight for weekly Illinois influenza hospital admissions.

Mechanism:
  1. Compute swly_date = target_end_date - 364 days (one year in weeks).
  2. Find the row in history closest to swly_date (within ±7 days). If found, use its admissions as swly_value.
  3. Compute a recent linear trend forecast from the last min(6, n) observations, extrapolated to target_end_date.
  4. Phase-adaptive blending (for lag_days <= 60):
     a. Find the closest row in history within ±14 days of swly_date (excluding the SWLY row itself).
     b. If a neighbor exists, compute last_year_slope as the rate of change around the SWLY point.
     c. Compute this_year_slope from the 6-week trend (b coefficient from OLS fit).
     d. Determine phase:
        - If |last_year_slope| < 3 or |this_year_slope| < 3: swly_weight = 0.5
        - Else if sign(last_year_slope) == sign(this_year_slope): swly_weight = 0.6
        - Else: swly_weight = 0.4
     e. forecast = swly_weight * swly_value + (1 - swly_weight) * trend_forecast
  5. For long-lag origins (lag_days > 60), use SWLY only (trend is unreliable at that distance).
  6. If no SWLY value found, fall back to trend_forecast.
  7. Clamp to >= 0.

Applicability:
  - In long-lag regimes (spring-to-winter gap), linear trend extrapolation fails badly.
    SWLY provides the correct seasonal level.
  - In short-lag regimes, phase detection aligns the blend weight with seasonal dynamics:
    when both seasons are in the same phase (rising or falling), SWLY is a more reliable anchor
    (weight 0.6). When phases conflict, the trend is more informative (weight 0.4).
  - This should outperform the parent's fixed lag-based weights by exploiting phase information.

Deviation from parent:
  - Replaces the fixed lag-based blending weights (0.5 for lag<=28, 0.7 for lag<=60) with
    phase-adaptive weights (0.4/0.5/0.6) for origins with lag_days <= 60.
  - Retains the parent's "SWLY only" behavior for lag_days > 60 where trend is unreliable.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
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
    date_diffs = (history["date"] - swly_date).abs()
    min_diff_idx = date_diffs.idxmin()
    min_diff = date_diffs.loc[min_diff_idx]

    if min_diff <= pd.Timedelta(days=7):
        swly_value = float(history.loc[min_diff_idx, "admissions"])
        swly_idx = min_diff_idx
    else:
        swly_value = None
        swly_idx = None

    # Step 2: Compute trend forecast from last min(6, n) observations
    n_use = min(6, n)
    recent = history.iloc[-n_use:].reset_index(drop=True)

    if n_use < 3:
        trend_forecast = last_obs_value
        this_year_slope = 0.0
    else:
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
        this_year_slope = b

    # Step 3: Phase-adaptive blending
    lag_days = (target_end_date - last_obs_date).days

    if swly_value is not None:
        if lag_days > 60:
            # Long lag: trend is unreliable, use SWLY only
            forecast = swly_value
        else:
            # Compute last_year_slope from closest neighbor
            last_year_slope = None
            # Find neighbors within ±14 days of swly_date, excluding the SWLY row itself
            neighbor_mask = (history["date"] - swly_date).abs() <= pd.Timedelta(days=14)
            neighbor_mask.loc[swly_idx] = False
            neighbors = history[neighbor_mask]

            if len(neighbors) >= 1:
                # Use the closest neighbor
                neighbor_date_diffs = (neighbors["date"] - swly_date).abs()
                closest_neighbor_idx = neighbor_date_diffs.idxmin()
                neighbor_date = history.loc[closest_neighbor_idx, "date"]
                neighbor_value = float(history.loc[closest_neighbor_idx, "admissions"])
                weeks_between = abs((neighbor_date - swly_date).days) / 7.0

                if weeks_between > 0:
                    # Compute slope in the time direction (positive = rising)
                    if neighbor_date < swly_date:
                        # Neighbor is before SWLY: slope going forward into SWLY
                        last_year_slope = (swly_value - neighbor_value) / weeks_between
                    else:
                        # Neighbor is after SWLY: slope going forward from SWLY
                        last_year_slope = (neighbor_value - swly_value) / weeks_between

            # Determine phase-adaptive weight
            if (
                last_year_slope is None
                or abs(last_year_slope) < 3
                or abs(this_year_slope) < 3
            ):
                swly_weight = 0.5
            elif np.sign(last_year_slope) == np.sign(this_year_slope):
                swly_weight = 0.6
            else:
                swly_weight = 0.4

            forecast = swly_weight * swly_value + (1 - swly_weight) * trend_forecast
    else:
        # Fallback: no SWLY available, use trend
        forecast = trend_forecast

    # Step 4: Clamp to nonnegative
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
