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

sample_id: n027. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n012-d001", "hypothesis": "For long-lag origins (161-203 days ahead, targeting the next flu season), the plain annual analogue captures the seasonal position but not the year-over-year intensity shift. Scaling the annual analogue by the ratio of the current season's recent 4-week average to last year's 4-week average at the same calendar positions accounts for seasons that are materially stronger or weaker than the prior year. Expected to reduce MAE on the 7 long-lag origins where the current season's trajectory provides information about next year's intensity.", "implementation_instructions": "Read task.json and history.csv as in the parent. Compute target_lag_days. For long-lag (target_lag_days > 14 and n_rows >= 55): (1) Find the annual analogue for the target: observation closest to target_end_date - 364 days. Call its value A. (2) Take the last 4 observations from history. For each, compute the corresponding date last year (date - 364 days) and find the closest observation in history. Compute the mean of these 4 last-year values; call it LY_avg. (3) Compute current_avg = mean of the last 4 observed values. (4) ratio = current_avg / LY_avg. If LY_avg < 50, fall back to the plain annual analogue A (no scaling). (5) prediction = ratio * A. (6) Clip ratio to [0.3, 3.0] to prevent extreme scaling. (7) Clip prediction to [0, infinity). For short-lag (target_lag_days <= 14): retain the parent's damped Holt logic unchanged. Fallbacks: if fewer than 4 of the last 4 observations have a matching last-year observation within 21 days, fall back to plain annual analogue A. If n_rows < 55, use median as in the parent.", "rationale": "In the long_lag case, the last 6 observations (2024-03-23 through 2024-04-27) show a declining tail of the current flu season with values 5911, 5445, 4951, 3957, 2860, 2337. The calendar row 2023-04-29 shows only 909 admissions at the same calendar position last year, indicating the current season's tail is roughly 2.5x stronger than last year's. The plain annual analogue gives 3422 (2023-11-18), but if the current season is ~2.5x stronger, the next season's peak may also be elevated. A ratio adjustment would scale the analogue upward, potentially reducing error if the intensity shift persists.", "title": "Seasonal-ratio adjusted annual analogue for long-lag origins", "check": {"case_id": "long_lag", "observation_dates": ["2023-04-29", "2023-11-18", "2024-04-27"], "expected": "The method retrieves A=3422 (2023-11-18) as the annual analogue. For the last 4 observations (2024-04-06 through 2024-04-27), it finds corresponding last-year values including 2023-04-29=909 in history. The ratio current_avg/LY_avg is computed (expected > 1.0 given the strong current season), and the prediction is ratio * 3422, which exceeds the plain analogue of 3422."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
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
