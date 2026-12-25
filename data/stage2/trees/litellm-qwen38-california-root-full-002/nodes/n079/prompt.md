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

sample_id: n079. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n038-d001", "hypothesis": "For the 7 long-lag origins, the parent's previous-year winter analogue assumes the current year follows the previous year. The last released observation and its prior-year analogue can indicate a year-over-year shift; a bounded multiplier on the parent long-lag base should reduce bias when the current year is atypical and remain near no-op when the ratio is close to 1. In the fixed long_lag case the 151/26 spring difference becomes a conservative 1.4 multiplier.", "implementation_instructions": "Keep the parent inputs, sorting, gap split, and short-lag logic unchanged. For gap_days > 28, first compute base_forecast using the parent long-lag logic: windowed analogue around target_end_date-364, optionally windowed analogue around target_end_date-728 with the parent 0.7/0.3 blend, and last-4-mean fallback. Use 364-day shifts to preserve the Saturday cycle. Find last_obs_analogue within 14 days of last_date-364. If last_obs > 5 and last_obs_analogue > 5, raw_ratio = last_obs / last_obs_analogue; otherwise raw_ratio = 1. Clip raw_ratio to [0.5, 2.0] and set scale = 1 + 0.4 * (clipped_ratio - 1). Multiply base_forecast by scale. If base_forecast is missing or nonfinite, use the mean of the last min(4,n) observations; if n=0 use 0. Clip the final forecast to 0 and replace nonfinite values with 0. Operations are deterministic and use only released rows.", "rationale": "Fixed long_lag shows the parent can use target analogue 2023-11-18=360 but discards last released 2024-04-27=151 and its annual analogue 2023-04-29=26, a large current-year versus previous-year spring level difference.", "title": "Bounded Seasonal Carry-Over Long-Lag Scaling", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "long-lag branch; 151/26 is clipped to 2 and scale=1.4, so prediction=1.4*parent long-lag base, where base uses 2023-11-18=360 in the one-year window; finite nonnegative."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 419.23191712991854. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Windowed Multi-Point Seasonal Analogue for Long-Lag Forecasts of Weekly
California Influenza Hospital Admissions.

Mechanism:
- Short-lag (gap <= 28 days, n >= 3): Blend 50/50 of damped linear trend
  and seasonal ratio (inherited from parent).
- Long-lag (gap > 28 days): Use a distance-weighted average of all
  observations within 21 days of the target's annual analogue date
  (target_end_date - 364 days). If observations are also available within
  21 days of the two-year analogue (target_end_date - 728 days), blend
  0.7 * recent_analogue + 0.3 * older_analogue.

Rationale: For the 7 long-lag origins (gaps 161-203 days), the single-point
annual analogue is noisy. Using a distance-weighted average of all
observations within 21 days of the target's annual analogue date reduces
variance from week-to-week fluctuation, capturing the seasonal level more
robustly than a single point.

Fallback: If no observations exist in either analogue window, use the mean
of the last min(4, n) observations.

The forecast is clipped to nonnegative and finite.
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


def windowed_analogue(df, target_analogue_date, window_days=21):
    """Compute inverse-distance-weighted average of observations within
    window_days of target_analogue_date.
    weight_i = 1 / (1 + |date_i - target_analogue_date| in days)
    Returns None if no observations found in the window."""
    mask = (df["date"] - target_analogue_date).abs() <= pd.Timedelta(days=window_days)
    subset = df[mask]
    if len(subset) == 0:
        return None
    distances = (
        subset["date"] - target_analogue_date
    ).abs().dt.total_seconds() / 86400.0
    weights = 1.0 / (1.0 + distances)
    values = subset["admissions"].values.astype(float)
    return float(np.sum(weights * values) / np.sum(weights))


def main():
    history_path = "./input/history.csv"
    task_path = "./input/task.json"
    output_path = "./working/prediction.json"

    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    os.makedirs("./working", exist_ok=True)

    last_date = df["date"].iloc[-1]
    gap_days = (target_end_date - last_date).days
    n = len(df)

    if gap_days <= 28 and n >= 3:
        # Short-lag: blend damped trend with seasonal ratio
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

        forecast = 0.5 * damped_trend + 0.5 * seasonal_forecast
    else:
        # Long-lag: windowed multi-point seasonal analogue
        target_analogue_date = target_end_date - pd.Timedelta(days=364)
        forecast_recent = windowed_analogue(df, target_analogue_date, window_days=21)

        target_analogue2_date = target_end_date - pd.Timedelta(days=728)
        forecast_older = windowed_analogue(df, target_analogue2_date, window_days=21)

        if forecast_recent is not None and forecast_older is not None:
            forecast = 0.7 * forecast_recent + 0.3 * forecast_older
        elif forecast_recent is not None:
            forecast = forecast_recent
        elif forecast_older is not None:
            forecast = forecast_older
        else:
            k = min(4, n)
            forecast = float(df["admissions"].iloc[-k:].mean())

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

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
