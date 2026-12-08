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

sample_id: n026. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n012-d000", "hypothesis": "During flu season, the target value is better predicted by last year's value at the same calendar position scaled by the year-over-year level ratio (current/last-year at the last observed date) than by extrapolating the recent trend. This captures the known seasonal shape while accounting for seasons that are stronger or weaker than the prior year. Expected to reduce MAE on the 28 short-lag origins where the seasonal position is well-defined and the damped Holt trend extrapolation may overshoot or undershoot the seasonal peak.", "implementation_instructions": "Read task.json and history.csv as in the parent. Compute target_lag_days = (target_end_date - last_date).days. For short-lag (target_lag_days <= 14 and n_rows >= 6): (1) Find the annual analogue for the target: the observation whose date is closest to target_end_date - 364 days. Call its value A. (2) Find the annual analogue for the last observed date: the observation whose date is closest to last_date - 364 days. Call its value B. (3) Compute ratio = last_observed_value / B. If B < 1, fall back to the parent's damped Holt. (4) prediction = ratio * A. (5) Clip to [0, infinity). For long-lag (target_lag_days > 14): retain the parent's logic (annual analogue at target - 364, or median if n_rows < 55). Fallbacks: if the annual-analogue search finds no observation within 21 days of the target date, fall back to damped Holt (parent's method). If B is zero or the ratio exceeds 3.0, cap the ratio at 3.0 to avoid extreme scaling from a near-zero denominator.", "rationale": "The parent's damped Holt extrapolates the recent linear trend on 10 points. In the short_lag case, the last 6 values are 287, 261, 548, 1070, 1440, 2516 — a rapidly accelerating sequence. A damped Holt with H=2 will extrapolate this acceleration forward, but the actual seasonal peak (per the 2023-11-25 value of 4387) constrains how high the target can go. The ratio 2516/2776 ≈ 0.91 applied to 4387 gives ≈ 3976, which anchors to the known seasonal shape rather than an unbounded trend.", "title": "Ratio-scaled annual analogue for short-lag origins", "check": {"case_id": "short_lag", "observation_dates": ["2023-11-25", "2023-11-11", "2024-11-09"], "expected": "The method retrieves A=4387 (2023-11-25) and B=2776 (2023-11-11) from history, computes ratio=2516/2776≈0.906, and outputs prediction≈3976. This branch is taken because target_lag_days=14 and n_rows=111>=6."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6278.191694493457. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Damped Holt exponential smoothing for short-lag origins, with annual analogue
fallback for long-lag origins.

Mechanism:
- For short-lag origins (target_lag_days <= 14 and n_rows >= 6): Apply damped
  Holt's method to the last min(10, n_rows) observations with alpha=0.5,
  beta=0.3, phi=0.85. The forecast horizon H = round(target_lag_days / 7)
  weeks. The damped trend prevents overshoot during deceleration and
  undershoot during acceleration compared to a simple linear fit.
- For long-lag origins (target_lag_days > 14): Use the annual analogue
  (closest observation to target_end_date - 364 days). If fewer than 55 rows,
  fall back to the median.
- Fallbacks: If n_rows < 4, use last observed value. If n_rows in [4,5] with
  short lag, use last observed value.

Deviation from plan: None material. The implementation follows the plan exactly.
"""

import json
import os

import numpy as np
import pandas as pd


def damped_holt_forecast(y, alpha, beta, phi, H):
    """
    Damped Holt exponential smoothing.

    Parameters:
        y: array of observed values (length n >= 2)
        alpha: level smoothing parameter
        beta: trend smoothing parameter
        phi: damping parameter
        H: forecast horizon in steps

    Returns:
        Point forecast for H steps ahead.
    """
    n = len(y)
    S = np.zeros(n)
    T = np.zeros(n)

    S[0] = y[0]
    T[0] = y[1] - y[0]

    for t in range(1, n):
        S[t] = alpha * y[t] + (1 - alpha) * (S[t - 1] + T[t - 1])
        T[t] = beta * (S[t] - S[t - 1]) + (1 - beta) * phi * T[t - 1]

    # Forecast: S[n-1] + sum_{h=1}^{H} phi^h * T[n-1]
    forecast = S[n - 1]
    for h in range(1, H + 1):
        forecast += (phi**h) * T[n - 1]

    return forecast


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)
    last_date = df["date"].iloc[-1]
    target_lag_days = (target_end_date - last_date).days

    if n_rows < 4:
        # Fallback: too few rows for any meaningful forecast
        prediction = float(df["admissions"].iloc[-1])
    elif target_lag_days <= 14 and n_rows >= 6:
        # Short-lag: damped Holt exponential smoothing
        n_window = min(10, n_rows)
        y = df["admissions"].tail(n_window).values.astype(float)

        H = max(1, round(target_lag_days / 7))

        alpha = 0.5
        beta = 0.3
        phi = 0.85

        prediction = damped_holt_forecast(y, alpha, beta, phi, H)
        prediction = max(0.0, float(prediction))
    elif target_lag_days <= 14:
        # Short-lag but insufficient rows (4 or 5): use last observed value
        prediction = float(df["admissions"].iloc[-1])
    else:
        # Long-lag: annual analogue at 364-day (52-week) offset
        if n_rows < 55:
            prediction = float(df["admissions"].median())
        else:
            target_minus_52 = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - target_minus_52).abs()
            idx = date_diffs.idxmin()
            prediction = float(df.loc[idx, "admissions"])

    # Ensure finite and nonnegative
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = float(df["admissions"].iloc[-1])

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
