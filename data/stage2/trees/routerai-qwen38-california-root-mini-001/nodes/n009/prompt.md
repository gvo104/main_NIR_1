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

sample_id: n009. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n003-d001", "hypothesis": "A linearly-weighted average of the last 6 observations (most recent weighted highest) estimates the current admission level and mild direction without the instability of full linear extrapolation. It stays bounded within the range of recent observations, avoiding the overshoot/undershoot that a fitted trend produces when the slope is noisy. For long lags where recent values are from a different season, fall back to the same-week-last-year value. Expected to outperform the parent because it never extrapolates beyond the observed range on short lags, and uses the correct seasonal anchor on long lags.", "implementation_instructions": "1. Read ./input/task.json for target_end_date; read ./input/history.csv, parse dates, sort by date. 2. Compute last_obs_date = df['date'].iloc[-1]; lag_days = (target_end_date - last_obs_date).days. 3. If lag_days <= 28: take last min(6, len(df)) observations as y. Compute weights w = np.arange(1, len(y)+1, dtype=float). forecast = np.dot(w, y) / np.sum(w). This is the weighted recent average. 4. If lag_days > 28: compute seasonal_target_date = target_end_date - pd.Timedelta(days=364). Find the row closest to seasonal_target_date within 14 days. If found, forecast = that row's admissions. If not found, take rows within 21 days of seasonal_target_date and use their median. If none, forecast = median of last 12 observations. 5. Clamp: forecast = max(0.0, forecast). If not finite, forecast = max(0.0, df['admissions'].iloc[-1]). 6. Write {'prediction': float(forecast)} to ./working/prediction.json.", "rationale": "The short_lag recent rows (30, 30, 70, 130, 89, 142) show a rising but noisy pattern. The parent's linear fit extrapolates beyond 142 based on the slope, which is sensitive to the single jump from 30 to 130. A weighted average (weights 1-6) gives ~101, staying within the observed range and reflecting the upward drift without overshooting. The persistence baseline (525 MAE) uses only the last value and ignores the broader recent context.", "title": "Weighted Recent Average with Seasonal Fallback", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"], "expected": "lag_days=14 (<=28), so weighted average of last 6 values [30,30,70,130,89,142] with weights [1..6]: (30+60+210+520+445+852)/21 = 2117/21 ≈ 100.8. Forecast should be approximately 100.8, within the observed range [30,142]."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 582.1248979591835. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Linear Trend Extrapolation (6-Week Window) for weekly California influenza hospital admissions.

Mechanism: Fits a linear OLS to the last 6 observations (or fewer if unavailable),
then extrapolates to the target date using the calendar gap in weeks.

Applicability: Best when the series is in a clear short-term trend (e.g., rising flu onset)
and the forecast horizon is short (1-2 weeks). For long lags (e.g., 200+ days), the
extrapolation degrades but clamping to 0 provides a safe fallback.

No material deviation from the planned mechanism.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Take last N=6 rows (or all if fewer)
    N = 6
    if len(df) < N:
        N = len(df)

    recent = df.tail(N).reset_index(drop=True)
    y = recent["admissions"].values.astype(float)
    x = np.arange(N, dtype=float)

    last_obs_date = recent["date"].iloc[-1]

    # Fallback: if N < 2, use naive (last value)
    if N < 2:
        forecast = max(0.0, y[-1])
    else:
        # Fit OLS: y = a + b*x
        coeffs = np.polyfit(x, y, 1)
        b, a = coeffs[0], coeffs[1]

        # Compute target_week_index from calendar dates
        target_week_index = (target_end_date - last_obs_date).days / 7.0

        # x_target
        x_target = (N - 1) + target_week_index

        # Forecast
        forecast = a + b * x_target

        # Clamp to nonnegative
        forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = max(0.0, y[-1])

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(forecast)}, f)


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
