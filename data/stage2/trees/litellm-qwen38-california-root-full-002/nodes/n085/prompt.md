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

sample_id: n085. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n041-d001", "hypothesis": "Averaging all observations within ±14 days of target_end_date - 364 days (typically 3-4 weekly points) reduces week-to-week noise in the annual analogue compared to using a single nearest point, improving accuracy on the 7 long-lag origins where the parent's single-point analogue is the sole forecast mechanism.", "implementation_instructions": "Read history.csv and task.json. Compute gap_days and h as before. If gap_days <= 28 and n >= 3: use damped OLS on last min(6,n) weeks (phi=0.7) as in direction 1. If gap_days > 28: compute anchor = target_end_date - 364 days. Select all rows where |date - anchor| <= 14 days. If count >= 1, forecast = mean of their admissions. If count == 0, expand window to ±21 days; if still 0, fall back to mean of last min(4,n) observations. Clip to [0, inf). Required inputs: history.csv, task.json. Fallback for zero observations in window: mean of last 4.", "rationale": "The parent uses a single nearest observation for the annual analogue. Weekly flu admissions vary substantially (e.g., short_lag calendar rows show 231 vs 459 one week apart), so a single point is a high-variance estimate of the seasonal level. A small window average provides a more robust central tendency.", "title": "Windowed Annual Analogue for Long Gaps", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18"], "expected": "Forecast is the mean of observations within ±14 days of 2023-11-18 (which has value 360); expected result in range [250, 450] reflecting the peak-season level"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 498.97489401533767. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Windowed Damped Holt Exponential Smoothing for weekly California influenza
hospital admissions.

Mechanism: When the gap between the last observation and target_end_date is
<= 28 days and at least 3 observations are available, apply Holt's damped
exponential smoothing (alpha=0.5, beta=0.3, phi=0.8) to only the last
min(12, n) observations. This windowed approach preserves the adaptive
level-and-trend tracking of Holt's method while eliminating contamination
from off-season (summer/early-fall) low values that would pull the level
estimate down in a full-series approach. The 12-week window captures the
accelerating trend into flu season without the drag of months of low
admissions.

Forecast h = gap_days/7.0 weekly steps ahead:
F = L + phi*T*(1-phi^h)/(1-phi)

If the Holt forecast is non-finite or negative, fall back to OLS damped
trend on last 6 weeks (phi=0.7).

Fallback for long gaps (>28 days) or n<3: annual analogue within 14 days
of target_end_date - 364 days, else mean of last 4 observations.

The forecast is clipped to be nonnegative and finite.
"""

import json
import os
import numpy as np
import pandas as pd


def holt_damped_forecast(y, alpha, beta, phi, h):
    """Apply Holt's damped exponential smoothing and forecast h steps ahead."""
    n = len(y)
    if n == 0:
        return 0.0
    if n == 1:
        L = y[0]
        T = 0.0
    else:
        L = y[0]
        T = y[1] - y[0]
        for t in range(1, n):
            L_prev = L
            L = alpha * y[t] + (1.0 - alpha) * (L + phi * T)
            T = beta * (L - L_prev) + (1.0 - beta) * phi * T

    if phi == 1.0:
        F = L + T * h
    else:
        F = L + phi * T * (1.0 - phi**h) / (1.0 - phi)
    return F


def ols_damped_trend(y, h, phi_ols=0.7):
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
    if phi_ols == 1.0:
        return y_last + b * h
    else:
        damped_sum = phi_ols * (1.0 - phi_ols**h) / (1.0 - phi_ols)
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
        # Main mechanism: Holt's damped exponential smoothing on last 12 weeks
        window = min(12, n)
        y_window = y[-window:]

        alpha = 0.5
        beta = 0.3
        phi = 0.8
        h = gap_days / 7.0

        forecast = holt_damped_forecast(y_window, alpha, beta, phi, h)

        # Fallback if Holt gives non-finite or negative
        if not np.isfinite(forecast) or forecast < 0:
            forecast = ols_damped_trend(y, h, phi_ols=0.7)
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
