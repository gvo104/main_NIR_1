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

sample_id: n069. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n033-d001", "hypothesis": "For the 7 long-lag origins (161–203 day lag), the parent uses raw SWLY with no adjustment for inter-seasonal strength differences. If this year's flu season peaked higher (or lower) than last year's, the November target should be proportionally scaled. Using the ratio of seasonal maxima as a multiplier on SWLY should reduce systematic bias on these origins.", "implementation_instructions": "1. Read history.csv and task.json. Compute swly_date = target_end_date - 364 days; find closest row within ±7 days for swly_value.\n2. Identify seasonal boundaries: assign each row to a season by the October-September calendar year containing its date (season label = year of the October start). For each season present in history, compute season_peak = max(admissions) for that season.\n3. Determine this_year_season = the season containing the last observation date. Determine last_year_season = the season containing swly_date.\n4. If both peaks exist and last_year_peak > 0: ratio = clip(this_year_peak / last_year_peak, 0.5, 2.0). Else: ratio = 1.0.\n5. For lag_days > 60: forecast = swly_value * ratio.\n6. For lag_days ≤ 60: use the same R²-adaptive blend as Direction 1 (or the parent's phase-adaptive blend as a baseline).\n7. If swly_value is None: fallback to linear trend from last 6 observations.\n8. Clamp to ≥ 0. Write prediction.json.\nFallback: if fewer than 2 seasons are present in history, ratio = 1.0 (use raw SWLY).", "rationale": "The long_lag fixed input (83 rows, 2022-10-01 to 2024-04-27) contains two full seasons. The 2023-2024 season peaks at 216 (2024-03-23) while the 2022-2023 season peak is available in the same file. The parent discards this multi-year information and uses only the single SWLY value of 72 (2023-11-18), ignoring that the relative seasonal strength may have shifted.", "title": "Seasonal peak-ratio calibration for long-lag SWLY", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2024-04-20", "2024-03-23"], "expected": "This year's peak ≈ 216, last year's peak is the max of the 2022-2023 season rows. ratio = 216/last_year_peak clipped to [0.5, 2.0]. Forecast = 72 × ratio, which differs from the parent's raw 72 unless ratio ≈ 1.0."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 216}, {"date": "2024-03-30", "admissions": 204}, {"date": "2024-04-06", "admissions": 182}, {"date": "2024-04-13", "admissions": 186}, {"date": "2024-04-20", "admissions": 122}, {"date": "2024-04-27", "admissions": 86}], "calendar_rows": [{"date": "2023-11-18", "admissions": 72}, {"date": "2023-04-29", "admissions": 19}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 280.2578884433939. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Geometric Trend for Rising Phase – Phase-Adaptive SWLY/Trend Blend.

Mechanism:
  1. Compute swly_date = target_end_date - 364 days. Find the closest row within ±7 days.
  2. Compute a trend forecast from the last min(6, n) observations:
     a. Fit a linear OLS trend to get this_year_slope (b coefficient).
     b. If this_year_slope > 2 (clearly rising) AND all recent values > 0:
        - Use the last 3 observations for a geometric rate:
          geo_rate = (y_last / y_first) ** (1 / 2)
        - Cap geo_rate at 3.0.
        - geo_forecast = y_last * geo_rate ** weeks_ahead
        - Use geo_forecast as the trend component.
     c. Otherwise (flat, declining, or zeros present):
        - Use the linear trend forecast (a + b * (n_use - 1 + weeks_ahead)).
  3. Phase-adaptive blending (for lag_days <= 60):
     a. Find the closest neighbor within ±14 days of swly_date (excluding SWLY row).
     b. Compute last_year_slope from the neighbor.
     c. Determine weight:
        - If |last_year_slope| < 3 or |this_year_slope| < 3: swly_weight = 0.5
        - Else if same sign: swly_weight = 0.6
        - Else: swly_weight = 0.4
     d. forecast = swly_weight * swly_value + (1 - swly_weight) * trend_forecast
  4. For long-lag origins (lag_days > 60): use SWLY only.
  5. If no SWLY value: use trend_forecast alone.
  6. Clamp to >= 0.

Rationale:
  During the flu ramp-up phase, admissions grow approximately exponentially,
  not linearly. A geometric extrapolation from the last 3 points better captures
  the acceleration, reducing under-prediction on short-lag origins during the
  rising phase. The geometric rate is capped at 3.0 to prevent explosion on
  noisy data.

Deviation from parent:
  - Replaces the linear trend component with a geometric (exponential) trend
    when the recent slope is clearly positive (> 2/week) and all recent values
    are strictly positive. All other logic (SWLY anchoring, phase-adaptive
    weights, long-lag behavior) is preserved from the parent.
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
        this_year_slope = b

        # Geometric trend for rising phase
        use_geometric = False
        if b > 2 and np.all(y > 0) and n_use >= 3:
            # Use last 3 observations for geometric rate
            y_last3 = y[-3:]
            if y_last3[0] > 0 and y_last3[-1] > 0:
                geo_rate = (y_last3[-1] / y_last3[0]) ** (1.0 / 2.0)
                geo_rate = min(geo_rate, 3.0)
                geo_forecast = y_last3[-1] * (geo_rate**weeks_ahead)
                geo_forecast = max(0.0, geo_forecast)
                use_geometric = True

        if use_geometric:
            trend_forecast = geo_forecast
        else:
            trend_forecast = a + b * (n_use - 1 + weeks_ahead)
            trend_forecast = max(0.0, trend_forecast)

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
