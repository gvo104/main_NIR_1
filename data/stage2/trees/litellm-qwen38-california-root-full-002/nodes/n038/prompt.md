# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly California influenza hospital admissions.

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
- 2022-10-01,68
- 2022-10-08,92
- 2022-10-15,87
- 2024-04-13,178
- 2024-04-20,154
- 2024-04-27,151

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n038. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n018-d000", "hypothesis": "For the 7 long-lag origins (gaps 161-203 days), the single-point annual analogue is noisy. Using a distance-weighted average of all observations within 21 days of the target's annual analogue date reduces variance from week-to-week fluctuation. Expected to reduce MAE contribution from long-lag origins by 10-30% by smoothing the seasonal reference.", "implementation_instructions": "When gap > 28 days: (1) Compute target_analogue = target_end_date - 364 days. (2) Find all rows in df where |date - target_analogue| <= 21 days. (3) If found, compute inverse-distance-weighted average: weight_i = 1/(1 + |date_i - target_analogue|.days), forecast_recent = sum(w_i * val_i) / sum(w_i). (4) Compute target_analogue2 = target_end_date - 728 days. Find all rows within 21 days of target_analogue2. If found, compute forecast_older similarly. (5) If both forecast_recent and forecast_older are available: forecast = 0.7 * forecast_recent + 0.3 * forecast_older. (6) If only one is available, use it. (7) Fallback if no observations in either window: mean of last min(4, n) observations. (8) Clip to nonnegative, ensure finite. Required inputs: history.csv (date, admissions), task.json (target_end_date). No additional data needed.", "rationale": "In the long_lag case, the target analogue date is 2023-11-18 with value 360. The parent uses this single point. However, nearby weeks in the same season (e.g., 2023-11-11, 2023-11-25) likely have different values due to week-to-week noise around the seasonal peak. Averaging over a window captures the seasonal level more robustly than a single point.", "title": "Windowed Multi-Point Seasonal Analogue for Long-Lag Forecasts", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27"], "expected": "Forecast is a distance-weighted average of all observations within 21 days of 2023-11-18 (target_end_date minus 364 days), bounded between the min and max of those observations; specifically the forecast should be in [200, 500] rather than an extreme ratio-based value."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 399.87022843804834. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Seasonal Ratio Blend for Short-Lag Forecasting of Weekly California
Influenza Hospital Admissions.

Mechanism: When the gap between the last observation and target_end_date is
<= 28 days and at least 3 observations are available, compute two estimates
and blend them 50/50:

(a) Damped linear trend: OLS on last min(6, n) observations with damping
    factor phi=0.7, extrapolated h = gap_days/7 weekly steps.

(b) Seasonal ratio: target_analogue_date = target_end_date - 364 days;
    last_obs_analogue_date = last_date - 364 days. Find the observation
    closest to each analogue date within 14 days. If both are found and
    last_obs_analogue > 0, then seasonal_forecast = last_obs *
    (target_analogue / last_obs_analogue). Otherwise fall back to
    damped_trend alone.

The blend is: forecast = 0.5 * damped_trend + 0.5 * seasonal_forecast.

Rationale: During the rising phase of flu season, the damped linear trend
underestimates acceleration because it fits a straight line to a convex
curve. The seasonal ratio from the previous year captures the true
non-linear shape of the seasonal peak build-up.

Fallback: When gap > 28 days or fewer than 3 observations, use an annual
analogue (observation closest to target_end_date - 364 days, within 14 days).
If no row is within 14 days, fall back to the mean of the last 4 observations.

The forecast is clipped to be nonnegative and finite.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_obs(df, target_date, max_days=14):
    """Find the observation closest to target_date within max_days.
    Returns the admissions value or None if not found."""
    diffs = (df["date"] - target_date).abs()
    idx = diffs.idxmin()
    min_diff = diffs.loc[idx]
    if min_diff <= pd.Timedelta(days=max_days):
        return float(df["admissions"].iloc[idx])
    return None


def main():
    # Read inputs
    history_path = "./input/history.csv"
    task_path = "./input/task.json"
    output_path = "./working/prediction.json"

    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Ensure working directory exists
    os.makedirs("./working", exist_ok=True)

    last_date = df["date"].iloc[-1]
    gap_days = (target_end_date - last_date).days

    n = len(df)

    if gap_days <= 28 and n >= 3:
        # Main mechanism: blend damped trend with seasonal ratio

        # (a) Damped linear trend
        k = min(6, n)
        recent = df.iloc[-k:]
        y = recent["admissions"].values.astype(float)
        x = np.arange(k, dtype=float)

        x_mean = x.mean()
        y_mean = y.mean()
        Sxx = np.sum((x - x_mean) ** 2)
        Sxy = np.sum((x - x_mean) * (y - y_mean))

        if Sxx == 0:
            b = 0.0
        else:
            b = Sxy / Sxx

        y_last = y[-1]
        h = gap_days / 7.0
        phi = 0.7

        if phi == 1.0:
            damped_trend = y_last + b * h
        else:
            damped_sum = phi * (1.0 - phi**h) / (1.0 - phi)
            damped_trend = y_last + b * damped_sum

        # (b) Seasonal ratio
        target_analogue_date = target_end_date - pd.Timedelta(days=364)
        last_obs_analogue_date = last_date - pd.Timedelta(days=364)

        target_analogue = find_closest_obs(df, target_analogue_date, max_days=14)
        last_obs_analogue = find_closest_obs(df, last_obs_analogue_date, max_days=14)

        if (
            target_analogue is not None
            and last_obs_analogue is not None
            and last_obs_analogue > 0
        ):
            seasonal_forecast = y_last * (target_analogue / last_obs_analogue)
        else:
            seasonal_forecast = damped_trend

        # (c) Blend
        forecast = 0.5 * damped_trend + 0.5 * seasonal_forecast
    else:
        # Fallback: annual analogue
        target_minus_364 = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - target_minus_364).abs()
        idx = diffs.idxmin()
        min_diff = diffs.loc[idx]

        if min_diff <= pd.Timedelta(days=14):
            forecast = float(df["admissions"].iloc[idx])
        else:
            k = min(4, n)
            forecast = float(df["admissions"].iloc[-k:].mean())

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write output
    prediction = {"prediction": float(forecast)}
    with open(output_path, "w") as f:
        json.dump(prediction, f)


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
