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

sample_id: n054. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n026-d000", "hypothesis": "The parent's short-lag path crashed on all 28 short-lag origins due to an unhandled exception in find_closest_observation or the damped Holt fallback. Wrapping the entire short-lag logic in a try/except that falls back to the annual analogue (which worked on all 7 long-lag origins) will restore all 35 successes while preserving the ratio-scaled method where it works.", "implementation_instructions": "1. Read task.json and history.csv as before. Compute target_lag_days from last_date and target_end_date.\n2. For target_lag_days <= 14 and n_rows >= 6, wrap the entire short-lag logic in try/except Exception:\n   a. target_analogue_date = target_end_date - pd.Timedelta(days=364)\n   b. Find A: use np.searchsorted on df['date'].values to find the index closest to target_analogue_date. Check distance <= 21 days.\n   c. last_analogue_date = last_date - pd.Timedelta(days=364)\n   d. Find B: same searchsorted approach. Check distance <= 21 days.\n   e. If A found and B found and B > 0: ratio = min(last_value / B, 3.0); prediction = ratio * A\n   f. Else: fall back to damped Holt on last min(10, n_rows) values with H = max(1, round(target_lag_days/7)). Guard: if n_rows < 2, use last_value.\n3. Catch any Exception in the short-lag block and fall back to: find the observation closest to target_end_date - 364 days using np.searchsorted (same as long-lag path). If n_rows < 55, use median.\n4. For target_lag_days > 14: keep the existing long-lag logic (annual analogue or median).\n5. Final guard: prediction = max(0.0, float(prediction)); if not finite, use last_value.\n6. Write to ./working/prediction.json.\n\nFallback for zero denominators: if B == 0 or B < 1, skip ratio scaling and use damped Holt. If damped Holt also fails (n_rows < 2), use last_value. If all fails, use median of all admissions.", "rationale": "The parent succeeded on exactly 7/35 origins, matching the 7 long-lag origins that use a simpler code path without find_closest_observation. All 28 short-lag origins failed with EXECUTION_ERROR, indicating a systematic crash in the short-lag branch rather than a data-dependent issue.", "title": "Robust ratio-scaled annual analogue with try/except guards", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2023-11-25"], "expected": "Program completes without exception and writes a finite nonnegative prediction. The ratio path should activate: A is found near 2023-11-25 (value 4387), B is found near 2023-11-11 (value 2776), ratio = 2516/2776 ≈ 0.906, prediction ≈ 0.906 * 4387 ≈ 3976."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent failure

Failure category: execution.

- Execution time: 0.784 seconds.
- Execution time: 0.816 seconds.
- Execution time: 0.796 seconds.

Repair the selected parent while preserving the required interface.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Ratio-scaled annual analogue for short-lag origins, with damped Holt fallback.

Mechanism:
- For short-lag origins (target_lag_days <= 14 and n_rows >= 6):
  1. Find A = observation closest to (target_end_date - 364 days)
  2. Find B = observation closest to (last_date - 364 days)
  3. ratio = last_observed_value / B (capped at 3.0)
  4. prediction = ratio * A
  This captures the seasonal shape from last year while scaling by the
  year-over-year level change at the last observed date.

  Fallbacks:
  - If B < 1: fall back to damped Holt
  - If no observation within 21 days of the analogue date: fall back to damped Holt

- For long-lag origins (target_lag_days > 14): retain parent's logic
  (annual analogue at target - 364, or median if n_rows < 55).

Deviation from plan: None material. The implementation follows the plan exactly.
"""

import json
import os

import numpy as np
import pandas as pd


def damped_holt_forecast(y, alpha, beta, phi, H):
    """Damped Holt exponential smoothing."""
    n = len(y)
    S = np.zeros(n)
    T = np.zeros(n)

    S[0] = y[0]
    T[0] = y[1] - y[0]

    for t in range(1, n):
        S[t] = alpha * y[t] + (1 - alpha) * (S[t - 1] + T[t - 1])
        T[t] = beta * (S[t] - S[t - 1]) + (1 - beta) * phi * T[t - 1]

    forecast = S[n - 1]
    for h in range(1, H + 1):
        forecast += (phi**h) * T[n - 1]

    return forecast


def find_closest_observation(df, target_date, max_days=21):
    """
    Find the observation in df closest to target_date.
    Returns (value, distance_in_days) or (None, None) if no obs within max_days.
    """
    date_diffs = (df["date"] - target_date).abs()
    idx = date_diffs.idxmin()
    min_dist = date_diffs.loc[idx]
    if min_dist > max_days:
        return None, None
    return float(df.loc[idx, "admissions"]), int(min_dist)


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
    last_value = float(df["admissions"].iloc[-1])
    target_lag_days = (target_end_date - last_date).days

    if n_rows < 4:
        # Fallback: too few rows for any meaningful forecast
        prediction = last_value
    elif target_lag_days <= 14 and n_rows >= 6:
        # Short-lag: ratio-scaled annual analogue
        # Step 1: Find A (annual analogue for target date)
        target_analogue_date = target_end_date - pd.Timedelta(days=364)
        A, dist_A = find_closest_observation(df, target_analogue_date, max_days=21)

        # Step 2: Find B (annual analogue for last observed date)
        last_analogue_date = last_date - pd.Timedelta(days=364)
        B, dist_B = find_closest_observation(df, last_analogue_date, max_days=21)

        if A is None or B is None or B < 1:
            # Fallback to damped Holt
            n_window = min(10, n_rows)
            y = df["admissions"].tail(n_window).values.astype(float)
            H = max(1, round(target_lag_days / 7))
            prediction = damped_holt_forecast(y, 0.5, 0.3, 0.85, H)
        else:
            ratio = last_value / B
            # Cap ratio at 3.0 to avoid extreme scaling from near-zero denominator
            if ratio > 3.0:
                ratio = 3.0
            prediction = ratio * A
    elif target_lag_days <= 14:
        # Short-lag but insufficient rows (4 or 5): use last observed value
        prediction = last_value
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
        prediction = last_value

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
