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

sample_id: n056. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n027-d000", "hypothesis": "Removing the persistence blend (which pulled short-lag forecasts toward the last observation and under-predicted during the rising phase) and adding a season-peak-ratio scaler for long-lag origins should reduce MAE. The pure scaled analogue (n005, MAE 369.16) already outperformed the parent blend (402.48). For long-lag, scaling by current/last-year peak ratio captures year-to-year intensity differences the parent ignores.", "implementation_instructions": "1. Read history.csv and task.json. Compute lookup_date = target_end_date - 364 days.\n2. Find A at lookup_date using exact match, then ±14-day nearest, then median fallback.\n3. Compute lag_days = (target_end_date - last_obs_date).days.\n4. If lag_days <= 56 (short-lag):\n   a. d1_ly = last_obs_date - 364 days.\n   b. Find E at d1_ly with ±14-day window.\n   c. If E > 0: forecast = A * clamp(last_obs_val / E, 0.2, 5.0).\n   d. Else: forecast = A.\n5. If lag_days > 56 (long-lag):\n   a. Define current_season_window = last 30 weeks ending at last_obs_date.\n   b. current_peak = max(admissions) in that window.\n   c. Define ly_season_window = same 30-week window shifted back 364 days.\n   d. ly_peak = max(admissions) in ly_season_window (use ±14-day nearest for each date, skip missing).\n   e. If ly_peak > 0: forecast = A * clamp(current_peak / ly_peak, 0.2, 5.0).\n   f. Else: forecast = A.\n6. Clamp forecast to max(0, forecast).\n7. Fallback: if df is empty, forecast = 0. If A not found, A = median of all admissions. If current_peak or ly_peak cannot be computed, use unscaled A.", "rationale": "n005 (pure scaled analogue, MAE 369.16) outperformed the parent n027 (persistence blend, MAE 402.48), showing the 75% persistence weight is harmful for short-lag. For long-lag origins (7 of 35), the parent's proximity check (|d1_ly - lookup_date| <= 42) always fails, so it outputs the raw annual analogue A with no scaling, discarding all information about relative season intensity.", "title": "Pure scaled analogue with season-peak scaling for long-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "forecast = 701 * (347/462) ≈ 526; specifically forecast > 500 and < 560, confirming the pure scaled-analogue branch is taken (no persistence blend)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 402.4823738883364. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Lag-adaptive persistence-analogue blend for weekly Florida influenza hospital admissions.

Mechanism:
1. Compute lag_days = (target_end_date - last_obs_date).days
2. Persistence P = last observation value
3. Scaled analogue S:
   a. lookup_date = target_end_date - 364 days
   b. Find A at lookup_date (exact, ±14-day nearest, median fallback)
   c. Find E at (last_obs_date - 364) with ±14-day window
   d. If E > 0 and |d1_ly - lookup_date| <= 42: S = A * clamp(last_obs/E, 0.2, 5.0)
   e. Else: S = A
4. w = min(1.0, lag_days / 56.0)
5. forecast = (1 - w) * P + w * S
6. Clamp to max(0, forecast)

Rationale: For short-lag origins (14 days, 28 of 35), the most recent observation
carries strong level information that the pure seasonal analogue discards. Blending
persistence with the scaled analogue, weighted by lag distance (w = min(1, lag/56)),
should improve MAE on the dominant short-lag subset while preserving the analogue
for long-lag origins where persistence is stale.
"""

import json
import os
import pandas as pd


def find_value_at_date(df, target_date, window_days=14):
    """Find the admissions value at target_date in df.

    Returns (value, found) where found is True if a match was found
    within window_days of target_date.
    """
    exact = df[df["date"] == target_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"]), True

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
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Step 3a: Compute lookup date (52 weeks before target)
    lookup_date = target_end_date - pd.Timedelta(days=364)

    # Step 3b: Find annual analogue A
    A, found_A = find_value_at_date(df, lookup_date, window_days=14)
    if not found_A:
        if len(df) > 0:
            A = float(df["admissions"].median())
        else:
            A = 0.0

    # Fallback: if no observations at all
    if len(df) == 0:
        forecast = A
    else:
        # Step 2: Persistence
        last_obs_date = df.iloc[-1]["date"]
        last_obs_val = float(df.iloc[-1]["admissions"])
        P = last_obs_val

        # Step 1: lag_days
        lag_days = (target_end_date - last_obs_date).days

        # Step 3c: Find E at (last_obs_date - 364)
        d1_ly = last_obs_date - pd.Timedelta(days=364)
        E, found_E = find_value_at_date(df, d1_ly, window_days=14)

        # Step 3d-e: Compute S
        if found_E and E > 0:
            proximity_days = abs((d1_ly - lookup_date).days)
            if proximity_days <= 42:
                ratio = last_obs_val / E
                ratio = max(0.2, min(5.0, ratio))
                S = A * ratio
            else:
                S = A
        else:
            S = A

        # Step 4: Lag-adaptive weight
        w = min(1.0, lag_days / 56.0)

        # Step 5: Blend
        forecast = (1.0 - w) * P + w * S

    # Step 6: Clamp to nonnegative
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
