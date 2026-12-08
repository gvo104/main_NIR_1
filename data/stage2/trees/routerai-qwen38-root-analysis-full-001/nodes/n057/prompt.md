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

sample_id: n057. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n027-d001", "hypothesis": "The annual analogue (last year's admissions at the same calendar position) provides a strong seasonal anchor that the parent discards entirely for short-lag origins. During flu season ramp-up and decline, pure trend extrapolation overshoots or undershoots because the trend is not linear. Blending 70% damped Holt with 30% annual analogue anchors the forecast to the known seasonal level, reducing error especially when the trend is changing direction. Expected benefit is concentrated on the 28 short-lag origins where the annual analogue is available in history.", "implementation_instructions": "Read task.json and history.csv as in the parent. Sort history by date. Compute target_lag_days. If n_rows < 4: prediction = last observed value. If target_lag_days <= 14 and n_rows >= 6: (1) Compute holt_forecast using damped Holt (alpha=0.5, beta=0.3, phi=0.85) on the last min(10, n_rows) observations with H = max(1, round(target_lag_days/7)). (2) Compute annual_analogue: find the row in history whose date is closest to target_end_date minus 364 days. If the absolute date difference is <= 28 days, set analogue_value to that row's admissions; otherwise set analogue_value to None. (3) If analogue_value is not None and analogue_value > 0: prediction = 0.7 * holt_forecast + 0.3 * analogue_value. Otherwise: prediction = holt_forecast. (4) Clip to [0, inf). If target_lag_days <= 14 and n_rows < 6: prediction = last observed value. If target_lag_days > 14: use the parent's seasonal-ratio adjusted annual analogue logic unchanged (find A at target minus 364, compute ratio from last 4 observations vs their last-year counterparts clipped to [0.3, 3.0], prediction = ratio * A; fallback to plain A if fewer than 4 matches or LY_avg < 50; if n_rows < 55 use median). Final guard: clip to [0, inf), replace non-finite with last observed. Write {\"prediction\": value} to ./working/prediction.json.", "rationale": "In the short_lag fixed input, the recent 6 observations show sharp acceleration (287 to 2516) while the calendar row for 2023-11-25 shows 4387. A pure damped Holt extrapolation on the last 10 points will be pulled down by earlier lower values and the damping factor, likely undershooting the true seasonal level. The annual analogue at 4387 provides the correct seasonal magnitude that the trend method alone cannot recover.", "title": "Holt-analogue blend for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2023-11-25"], "expected": "the annual analogue component equals 4387 (value at 2023-11-25, closest to target 2024-11-23 minus 364 days) and the final prediction equals 0.7 times the damped Holt forecast plus 0.3 times 4387, which should exceed the pure Holt forecast"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 7050.134551636314. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Seasonal-ratio adjusted annual analogue for long-lag origins, with damped Holt
exponential smoothing for short-lag origins.

Mechanism:
- For short-lag origins (target_lag_days <= 14 and n_rows >= 6): Apply damped
  Holt's method to the last min(10, n_rows) observations with alpha=0.5,
  beta=0.3, phi=0.85. The forecast horizon H = max(1, round(target_lag_days/7)).
- For long-lag origins (target_lag_days > 14 and n_rows >= 55):
  1. Find annual analogue A: the observation closest to target_end_date - 364 days.
  2. Take the last 4 observations. For each, find the closest observation in
     history to (that date - 364 days). Require within 21 days.
  3. Compute ratio = current_avg / LY_avg, clipped to [0.3, 3.0].
  4. prediction = ratio * A, clipped to [0, infinity).
  Fallbacks: if LY_avg < 50 or fewer than 4 of the last 4 observations have a
  matching last-year observation within 21 days, use plain annual analogue A.
- For long-lag with n_rows < 55: use median of all admissions.
- Fallbacks: if n_rows < 4, use last observed value.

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
        prediction = damped_holt_forecast(y, 0.5, 0.3, 0.85, H)
        prediction = max(0.0, float(prediction))
    elif target_lag_days <= 14:
        # Short-lag but insufficient rows (4 or 5): use last observed value
        prediction = float(df["admissions"].iloc[-1])
    else:
        # Long-lag branch
        if n_rows < 55:
            prediction = float(df["admissions"].median())
        else:
            # Step 1: Annual analogue A
            target_minus_52 = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - target_minus_52).abs()
            idx = date_diffs.idxmin()
            A = float(df.loc[idx, "admissions"])

            # Step 2: Last 4 observations and their last-year counterparts
            last4 = df.tail(4)
            current_vals = last4["admissions"].values.astype(float)
            current_avg = float(np.mean(current_vals))

            ly_vals = []
            matches = 0
            for _, row in last4.iterrows():
                ly_date = row["date"] - pd.Timedelta(days=364)
                diffs = (df["date"] - ly_date).abs()
                min_diff = diffs.min()
                if min_diff <= pd.Timedelta(days=21):
                    ly_idx = diffs.idxmin()
                    ly_vals.append(float(df.loc[ly_idx, "admissions"]))
                    matches += 1

            # Fallback: if fewer than 4 of last 4 have matching last-year obs
            if matches < 4:
                prediction = A
            else:
                LY_avg = float(np.mean(ly_vals))
                if LY_avg < 50:
                    # Fallback: denominator too small, use plain analogue
                    prediction = A
                else:
                    ratio = current_avg / LY_avg
                    ratio = float(np.clip(ratio, 0.3, 3.0))
                    prediction = ratio * A
                    prediction = max(0.0, float(prediction))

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
