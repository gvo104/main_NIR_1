# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Florida influenza hospital admissions.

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
- 2022-10-01,78
- 2022-10-08,113
- 2022-10-15,101
- 2024-04-13,328
- 2024-04-20,243
- 2024-04-27,266

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n060. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n029-d000", "hypothesis": "The 2-observation averaging in the parent introduces bias during seasonal transitions: when the most recent week spikes (e.g., 347 after 101), the 2-obs average (224) underestimates the current level relative to the year-ago equivalent. Using only the most recent observation (v2/E2) captures the instantaneous intensity ratio more accurately. Expected to recover n005-level performance (~369 MAE) while retaining the corrected lag classification.", "implementation_instructions": "1. Read task.json and history.csv as in parent. 2. Compute lookup_date = target_end_date - 364 days. 3. Find A at lookup_date (exact, then ±14-day nearest, then median fallback). 4. Compute lag_diff = (target_end_date - last_obs_date).days. 5. If lag_diff <= 42 (short-lag): a. Take the most recent observation (d2, v2). b. Compute d2_ly = d2 - 364. c. Find E2 at d2_ly using find_value_at_date (exact, ±14-day nearest). d. If E2 found and E2 > 0: scale = v2 / E2, clamped to [0.2, 5.0]; forecast = A * scale. e. If E2 not found or E2 == 0: forecast = A. 6. If lag_diff > 42 (long-lag): forecast = A. 7. Clamp to max(0, forecast). 8. Fallback: if history < 4 rows, use median as A, skip scaling. Required inputs: task.json (target_end_date), history.csv (date, admissions). No training needed. Deterministic, runs in <1 second.", "rationale": "n005 (single-obs scale, MAE 369.16) outperformed n029 (2-obs scale, MAE 418.05) by 49 points. The smoothing hypothesis—that averaging reduces variance—was refuted by the score difference. The parent's lag classification fix (using target_end_date - L instead of L - lookup_date) is preserved.", "title": "Single-observation seasonal scale (revert smoothing)", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "forecast = 701 * (347/462) ≈ 526.5 (A=701 from 2023-11-25, v2=347 from 2024-11-09, E2=462 from 2023-11-11)"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 418.0506326496184. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Smoothed 2-observation seasonal scale for short-lag origins in weekly Florida influenza hospital admissions forecasting.

Mechanism:
1. Read task.json and history.csv.
2. Compute lookup_date = target_end_date - 364 days (52 weeks, preserves Saturday).
3. Find annual analogue A at lookup_date (exact match, then ±14-day nearest, then median fallback).
4. Determine lag: lag_diff = (target_end_date - last_obs_date).days.
5. For short-lag (lag_diff <= 42):
   a. Take the last 2 observations: (d1, v1) and (d2, v2) where d2 is the most recent.
   b. Compute d1_ly = d1 - 364, d2_ly = d2 - 364.
   c. Find E1 at d1_ly and E2 at d2_ly using find_value_at_date (exact, ±14-day nearest).
   d. If both E1 and E2 found and > 0:
      V_avg = (v1 + v2) / 2
      E_avg = (E1 + E2) / 2
      scale = V_avg / E_avg, clamped to [0.2, 5.0]
      forecast = A * scale
   e. If only one E found and > 0, use that single ratio (v_for_that_one / E) clamped to [0.2, 5.0].
   f. If neither found or both zero: forecast = A.
6. For long-lag (lag_diff > 42): forecast = A (no adjustment).
7. Clamp to max(0, forecast).
8. Fallback: if history < 4 rows, use median as A and skip scaling.

Applicability: Averaging the last 2 observations and their 364-day-prior equivalents
reduces variance in the scale factor compared to using a single observation,
producing a more stable forecast when the most recent week may be noisy.

Deviation from parent: The parent used (L - lookup_date).days to classify short vs long lag,
which conflates the observation-to-target gap with the annual cycle position. This
implementation uses (target_end_date - L).days, which directly measures how recent the
data is relative to the forecast target, matching the direction's intent.

Deterministic. No training required. Runs in well under 1 second per origin.
"""

import json
import os
import pandas as pd


def find_value_at_date(df, target_date, window_days=14):
    """Find the admissions value at target_date in df.

    Returns (value, found) where found is True if a match was found
    within window_days of target_date.
    """
    # Exact match
    exact = df[df["date"] == target_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"]), True

    # ±window_days nearest
    lower = target_date - pd.Timedelta(days=window_days)
    upper = target_date + pd.Timedelta(days=window_days)
    mask = (df["date"] >= lower) & (df["date"] <= upper)
    candidates = df[mask].copy()

    if len(candidates) > 0:
        candidates["distance"] = (candidates["date"] - target_date).abs()
        candidates = candidates.sort_values("distance")
        return float(candidates.iloc[0]["admissions"]), True

    return None, False


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback for very short history
    if len(df) < 4:
        A = float(df["admissions"].median())
        forecast = max(0.0, A)
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": forecast}, f)
        return

    # Step 1: Compute lookup date (52 weeks before target)
    lookup_date = target_end_date - pd.Timedelta(days=364)

    # Step 2: Find annual analogue A
    A, found_A = find_value_at_date(df, lookup_date, window_days=14)
    if not found_A:
        A = float(df["admissions"].median())

    # Step 3: Get last observation date
    L = df.iloc[-1]["date"]

    # Step 4: Determine lag (gap between last observation and target)
    lag_diff = (target_end_date - L).days

    if lag_diff <= 42:
        # Short-lag: smoothed 2-observation scale
        # Step 5a: Last 2 observations (d1 is second-to-last, d2 is most recent)
        d1 = df.iloc[-2]["date"]
        v1 = float(df.iloc[-2]["admissions"])
        d2 = df.iloc[-1]["date"]
        v2 = float(df.iloc[-1]["admissions"])

        # Step 5b: Last-year-equivalent dates
        d1_ly = d1 - pd.Timedelta(days=364)
        d2_ly = d2 - pd.Timedelta(days=364)

        # Step 5c: Find E1 and E2
        E1, found_E1 = find_value_at_date(df, d1_ly, window_days=14)
        E2, found_E2 = find_value_at_date(df, d2_ly, window_days=14)

        # Step 5d/e/f
        if found_E1 and found_E2 and E1 > 0 and E2 > 0:
            V_avg = (v1 + v2) / 2.0
            E_avg = (E1 + E2) / 2.0
            scale = V_avg / E_avg
            scale = max(0.2, min(5.0, scale))
            forecast = A * scale
        elif found_E1 and E1 > 0:
            scale = v1 / E1
            scale = max(0.2, min(5.0, scale))
            forecast = A * scale
        elif found_E2 and E2 > 0:
            scale = v2 / E2
            scale = max(0.2, min(5.0, scale))
            forecast = A * scale
        else:
            forecast = A
    else:
        # Long-lag: no adjustment, use raw annual analogue
        forecast = A

    # Step 7: Clamp to nonnegative
    forecast = max(0.0, forecast)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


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
