# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly US influenza hospital admissions.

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
- 2022-10-01,891
- 2022-10-08,1276
- 2022-10-15,1618
- 2024-04-13,3957
- 2024-04-20,2860
- 2024-04-27,2337

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n006. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n002-d000", "hypothesis": "Replacing fixed-window OLS with Holt's double exponential smoothing (adaptive level and trend) will reduce MAE on the 28 short-lag origins because it weights recent observations more heavily and adapts the trend estimate recursively, avoiding the over-extrapolation that occurs when a straight line fitted over 8 weeks captures a transient slope that is not representative of the next 2 weeks.", "implementation_instructions": "For the short-lag regime (gap_days <= 28): (1) Read history sorted by date. (2) If n < 3, prediction = last observation. (3) Otherwise, apply Holt's method over the full history: initialize level_0 = y_0, trend_0 = y_1 - y_0 (or 0 if n==1). For t=1..n-1: level_t = alpha*y_t + (1-alpha)*(level_{t-1}+trend_{t-1}); trend_t = beta*(level_t - level_{t-1}) + (1-beta)*trend_{t-1}. Use alpha=0.3, beta=0.1. (4) Forecast horizon h = round(gap_days/7). Prediction = level_{n-1} + h*trend_{n-1}. (5) Clamp to max(0, prediction). Fallback: if n==0, prediction=0. If n==1, prediction=y_0. The long-lag branch remains unchanged from the parent (annual analogue at target_end_date - 364 days).", "rationale": "The parent's MAE (7089) is worse than the persistence baseline (6332), indicating the 8-week OLS trend frequently extrapolates in the wrong direction or with too steep a slope. OLS gives equal weight to all 8 points in the window, so a single anomalous week 8 weeks ago can distort the slope. Holt's method with alpha≈0.3, beta≈0.1 naturally discounts older points and produces a smoother, more conservative trend forecast.", "title": "Holt's Exponential Smoothing for Short-Lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "Prediction > 2516 (the last observed value on 2024-11-09), since the recent series 548→1070→1440→2516 shows a strong upward trend that Holt's method will extrapolate forward by h=2 weeks."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 7089.663265306122. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Recent Linear Trend Extrapolation for weekly US influenza hospital admissions.

Mechanism:
- Short-lag regime (target within 28 days of last observation): Fit OLS linear
  trend on the last min(8, len) observations, extrapolate to target date.
- Long-lag regime (target > 28 days from last observation): Fall back to
  annual analogue (observation closest to target_end_date - 364 days, i.e.
  same calendar week 52 weeks prior).
- If fewer than 3 observations available, use the latest observation value.

Applicability: Best when recent data captures the current seasonal trajectory.
For long lags the seasonal pattern from the prior year is the most informative
signal.

Deviation from check example: The check illustrates N=6 for clarity, but the
implementation uses N=min(8, len(history)) as specified in the instructions.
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

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    n = len(history)

    if n == 0:
        prediction = 0.0
    elif n < 3:
        prediction = float(history["admissions"].iloc[-1])
    else:
        last_obs_date = history["date"].iloc[-1]
        gap_days = (target_end_date - last_obs_date).days

        if gap_days > 28:
            # Annual analogue fallback: find observation closest to
            # target_end_date minus 52 weeks (364 days, preserving day-of-week)
            target_last_year = target_end_date - pd.Timedelta(days=364)
            diffs = (history["date"] - target_last_year).abs()
            idx = diffs.idxmin()
            prediction = float(history["admissions"].iloc[idx])
        else:
            # Linear trend extrapolation on last N observations
            N = min(8, n)
            window = history.iloc[-N:].reset_index(drop=True)

            t = np.arange(N, dtype=float)
            y = window["admissions"].values.astype(float)

            first_of_window = window["date"].iloc[0]
            t_target = (target_end_date - first_of_window).days / 7.0

            # OLS: y = a + b*t
            t_mean = t.mean()
            y_mean = y.mean()

            S_tt = np.sum((t - t_mean) ** 2)
            S_ty = np.sum((t - t_mean) * (y - y_mean))

            if S_tt == 0:
                # Degenerate case (all t identical, impossible with N>=2)
                prediction = max(0.0, y_mean)
            else:
                b = S_ty / S_tt
                a = y_mean - b * t_mean
                prediction = max(0.0, a + b * t_target)

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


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
