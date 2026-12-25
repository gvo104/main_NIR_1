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

sample_id: n082. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n040-d000", "hypothesis": "For 14-day origins, prior-year target and prior-year same last-observation dates give seasonal shape. Scaling the prior-year target by current last / prior last ratio uses current season intensity. Expected effect: better than the repeated damped-OLS trend when the local 6-week slope misses seasonal acceleration, especially when both 364-day anchors exist within 14 days.", "implementation_instructions": "Read history.csv and task.json; sort by date. Compute last_date, target_end_date, gap_days. If gap_days<=28: find A_target as admissions at the nearest date to target_end_date-364 within 14 days; find A_last as admissions at the nearest date to last_date-364 within 14 days. If A_target exists and A_last>0, forecast = A_target * clip(last_admissions / A_last, 0.5, 2.0). If A_target exists but A_last is missing or <=0, forecast = A_target. If A_target is missing, fall back to the parent damped OLS trend on the last 6 weeks (x=0..5, phi=0.7, h=gap_days/7); if fewer than 3 rows, use the last observation or 0. If gap_days>28, keep the parent fallback: nearest target-364 within 14 days, else mean of last 4. Clip to nonnegative, replace nonfinite with 0, and write the required prediction JSON. No training.", "rationale": "short_lag releases 2023-11-25=459 (target-364) and 2023-11-11=231 (last-364) while current last 2024-11-09 is 142; the parent gap<=28 branch discards these annual anchors.", "title": "Seasonal-ratio short-lag forecast", "check": {"case_id": "short_lag", "observation_dates": ["2023-11-25", "2023-11-11", "2024-11-09"], "expected": "Uses seasonal-ratio branch; A_target=459, A_last=231, last=142, ratio=142/231 unclipped, prediction=459*142/231 about 282.15, finite nonnegative."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 465.63194285714286. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Damped OLS Trend on Last 6 Weeks for weekly California influenza
hospital admissions.

Mechanism: When the gap between the last observation and target_end_date is
<= 28 days and at least 3 observations are available, fit an OLS linear
trend on the last 6 observations (x = [0, 1, ..., 5]). The slope b captures
the recent trend, which is the dominant signal for a short-horizon forecast
during the rising flu phase. The forecast uses a damped trend extrapolation:

    F = y_last + b * phi * (1 - phi^h) / (1 - phi),  phi = 0.7, h = gap_days/7

This avoids the contamination from off-season observations that plagues
full-series Holt exponential smoothing (parent MAE 501.55). The damped OLS
approach (ancestor n008) achieved MAE 465.63.

Fallback for gap_days > 28 or n < 3: annual analogue (closest observation
date to target_end_date - 364 days within 14 days), else mean of last 4.
Fallback for Sxx == 0 (zero variance in x, which cannot happen with 6 points
but guards against edge cases): use last observation value.

The forecast is clipped to be nonnegative and finite.
"""

import json
import os
import numpy as np
import pandas as pd


def ols_damped_trend(y, h, phi=0.7):
    """OLS on last min(6, n) observations with damped trend extrapolation."""
    k = min(6, len(y))
    recent = y[-k:]
    x = np.arange(k, dtype=float)
    y_arr = recent.astype(float)
    x_mean = x.mean()
    y_mean = y_arr.mean()
    Sxx = np.sum((x - x_mean) ** 2)
    Sxy = np.sum((x - x_mean) * (y_arr - y_mean))
    if Sxx == 0:
        b = 0.0
    else:
        b = Sxy / Sxx
    y_last = y_arr[-1]
    if phi == 1.0:
        return y_last + b * h
    else:
        damped_sum = phi * (1.0 - phi**h) / (1.0 - phi)
        return y_last + b * damped_sum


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
    y = df["admissions"].values.astype(float)

    if gap_days <= 28 and n >= 3:
        # Main mechanism: damped OLS trend on last 6 weeks
        h = gap_days / 7.0
        forecast = ols_damped_trend(y, h, phi=0.7)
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
