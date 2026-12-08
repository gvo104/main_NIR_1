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

sample_id: n056. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n027-d000", "hypothesis": "The seasonal-ratio computed from only 4 observations and their last-year counterparts is noisy and amplifies estimation error. The plain annual analogue (closest observation to target_end_date minus 364 days) was the long-lag method in n012 which achieved MAE 6278, 772 points better than the parent's 7050. Reverting the long-lag branch to plain analogue should recover this gap across the 7 long-lag origins while preserving the damped Holt short-lag branch that already performs well.", "implementation_instructions": "Read task.json and history.csv as in the parent. Sort history by date. Compute target_lag_days as (target_end_date - last_observed_date).days. If n_rows < 4: prediction = last observed value. If target_lag_days <= 14 and n_rows >= 6: apply damped Holt (alpha=0.5, beta=0.3, phi=0.85) to the last min(10, n_rows) observations with H = max(1, round(target_lag_days/7)); clip to [0, inf). If target_lag_days <= 14 and n_rows < 6: prediction = last observed value. If target_lag_days > 14 (long-lag branch): compute target_minus_52 = target_end_date - Timedelta(days=364). Find the row in history whose date is closest to target_minus_52. If the absolute date difference is <= 28 days, set prediction to that row's admissions value. Otherwise (no observation within 28 days of target minus 364), set prediction to the median of all admissions in history. Fallback: if the median is not finite or n_rows == 0, use 0.0. Final guard: clip prediction to [0, inf) and replace non-finite values with the last observed admissions. Write {\"prediction\": value} to ./working/prediction.json.", "rationale": "The parent's MAE (7050.13) is 772 points worse than n012 (6278.19), and the only structural difference between them is the seasonal-ratio adjustment on the long-lag branch. The ratio uses 4 current observations matched to 4 last-year observations; during flu season these pairs span different phases of the epidemic curve, making the ratio unstable and the adjustment counterproductive.", "title": "Revert long-lag to plain annual analogue", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27", "2024-03-23"], "expected": "prediction equals 3422, the admissions value at 2023-11-18 which is the closest observation to target_end_date (2024-11-16) minus 364 days"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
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
