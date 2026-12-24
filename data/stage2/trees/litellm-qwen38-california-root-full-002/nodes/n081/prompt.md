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

sample_id: n081. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n039-d001", "hypothesis": "During the rising phase of flu season, admissions grow approximately exponentially. A log-linear fit captures this convex acceleration better than a damped linear trend, reducing systematic under-prediction on short-lag origins where the season is building toward peak.", "implementation_instructions": "Read history.csv and task.json as before. In the short-lag branch (gap≤28, n≥3): (1) Exponential trend: take last k=min(6,n) weeks. Compute log_y = ln(max(y,1)) to avoid log(0). Fit log_y = a + b*x via OLS (x=0..k-1). If b > 0 (rising phase), trend_est = exp(a + b*(k-1 + h)) where h=gap/7. If b ≤ 0, fall back to damped linear trend (same as parent: OLS slope, phi=0.7). (2) Seasonal ratio: same as parent (single-point ratio: last_obs × target_analogue / last_obs_analogue, with fallback to damped trend if not found). (3) Blend: forecast = 0.3 × trend_est + 0.7 × forecast_seasonal. Fallback for long-lag: same as parent. Clip to ≥0, ensure finite. Write to ./working/prediction.json.", "rationale": "The short-lag recent observations (30, 30, 70, 130, 89, 142) show accelerating growth. The parent's damped linear trend (slope≈22.8/week, damped to ≈169) underestimates the convex shape. A log-linear fit on these 6 points yields a positive slope (≈0.33/week in log-space), and extrapolating 2 weeks ahead gives ≈306, better matching the seasonal ratio's ≈282 than the linear trend's ≈169.", "title": "Exponential trend for rising-phase acceleration", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-19", "2024-10-26", "2024-11-09"], "expected": "Short-lag branch taken. Log-linear fit on last 6 weeks (including 70, 130, 142) yields positive slope b>0, so exponential branch is used. Extrapolation 2 weeks ahead produces a positive finite forecast greater than the damped linear trend estimate."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 419.3199762917708. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Increased Seasonal Ratio Weight in Short-Lag Blend for Weekly California
Influenza Hospital Admissions Forecasting.

Mechanism: When the gap between the last observation and target_end_date is
<= 28 days and at least 3 observations are available, compute two estimates
and blend them with weights 0.3 (damped trend) and 0.7 (seasonal ratio):

(a) Damped linear trend: OLS on last min(6, n) observations with damping
    factor phi=0.7, extrapolated h = gap_days/7 weekly steps.

(b) Seasonal ratio: target_analogue_date = target_end_date - 364 days;
    last_obs_analogue_date = last_date - 364 days. Find the observation
    closest to each analogue date within 14 days. If both are found and
    last_obs_analogue > 0, then seasonal_forecast = last_obs *
    (target_analogue / last_obs_analogue). Otherwise fall back to
    damped_trend alone.

The blend is: forecast = 0.3 * damped_trend + 0.7 * seasonal_forecast.

Rationale: During the rising phase of flu season, the damped linear trend
underestimates acceleration because it fits a straight line to a convex
curve. The seasonal ratio from the previous year captures the true
non-linear shape of the seasonal peak build-up. Increasing the seasonal
ratio weight from 0.5 to 0.7 reduces systematic under-prediction on the
short-lag origins where the previous year's trajectory is more informative
than a linear extrapolation.

Fallback: When gap > 28 days or fewer than 3 observations, use an annual
analogue (observation closest to target_end_date - 364 days, within 14 days).
If no row is within 14 days, fall back to the mean of the last 4 observations.

The forecast is clipped to be nonnegative and finite.

Deviation from parent: Only the blend weight in the short-lag branch is
changed from 0.5/0.5 to 0.3/0.7. All other logic is identical.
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

        # (c) Blend with increased seasonal ratio weight
        forecast = 0.3 * damped_trend + 0.7 * seasonal_forecast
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
