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

sample_id: n029. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n013-d001", "hypothesis": "Using a single observation V for the scale factor (V/E) is sensitive to weekly noise (e.g., a spike week inflates the scale). Averaging the last 2 observations and their 364-day-prior equivalents reduces variance in the scale, producing a more stable forecast for the 28 short-lag origins.", "implementation_instructions": "1. Read task.json and history.csv as before.\n2. Compute lookup_date = target_end_date - 364 days.\n3. Find A at lookup_date (exact, ±14-day nearest, median fallback).\n4. For short-lag (lag_diff <= 42):\n   a. Take the last 2 observations: (d1, v1) and (d2, v2) where d2 is the most recent.\n   b. Compute d1_ly = d1 - 364, d2_ly = d2 - 364.\n   c. Find E1 at d1_ly and E2 at d2_ly using find_value_at_date (exact, ±14-day nearest).\n   d. If both E1 and E2 are found and both > 0:\n      V_avg = (v1 + v2) / 2\n      E_avg = (E1 + E2) / 2\n      scale = V_avg / E_avg, clamped to [0.2, 5.0]\n      forecast = A * scale\n   e. If only one E is found and > 0, use that single ratio (v_for_that_one / E) as fallback.\n   f. If neither found or both zero: forecast = A.\n5. For long-lag (lag_diff > 42): forecast = A (no adjustment).\n6. Clamp to max(0, forecast).\n7. Fallback: if history < 4 rows, use median as A and skip scaling.\nRequired inputs: task.json, history.csv. No additional data needed.", "rationale": "In the short_lag case, the last observation is 347 while the prior week is 101 — a 3.4x jump. The current parent uses 347/462 = 0.751 as the scale. If 347 is partly noise, the true scale is lower. Averaging the last two (mean=224) with their last-year equivalents would produce a more robust scale factor.", "title": "Smooth short-lag scale with 2-observation average", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-02", "2024-11-09", "2023-11-11"], "expected": "scale is computed as mean(101, 347) / mean(E_at_2023-11-04, 462) rather than the single ratio 347/462; forecast = 701 * that smoothed scale"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 580.4386687730708. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Season-intensity ratio adjustment for long-lag origins in weekly Florida influenza hospital admissions forecasting.

Mechanism:
1. Read task.json and history.csv.
2. Compute lookup_date = target_end_date - 364 days (52 weeks, preserves Saturday).
3. Find annual analogue A at lookup_date (exact match, then ±14-day nearest, then median fallback).
4. Determine if this is a long-lag origin: let L = last observation date.
   If (L - lookup_date).days > 42, proceed with season-intensity adjustment;
   otherwise use parent logic (scaled seasonal analogue with proximity guard).
5. For long-lag origins:
   a. Take the last 4 observations (c1..c4, v1..v4).
   b. Compute last-year-equivalent dates: ci_ly = ci - 364 days.
   c. For each ci_ly, find value Ei in history (exact, ±14-day nearest).
   d. If at least 3 of 4 Ei are found and all found Ei > 0:
      season_ratio = mean(v1..v4) / mean(found_Ei), clamped to [0.5, 2.0].
      forecast = A * season_ratio.
   e. Else: forecast = A (raw annual analogue).
6. For short-lag origins (parent logic):
   a. L_ly = L - 364 days. Find E at L_ly (exact, ±14-day nearest).
   b. If E found, E > 0, and |L_ly - lookup_date| <= 42:
      scale = V / E, clamped to [0.2, 5.0]; forecast = A * scale.
   c. Else: forecast = A.
7. Clamp forecast to max(0, forecast).
8. Fallback: if history has fewer than 8 rows, use median of all values as A and skip adjustment.

Applicability: The season-intensity adjustment captures year-over-year epidemic strength
differences for long-lag origins where the parent's proximity guard would discard the
scaling entirely. The clamped ratio hedges between underforecasting (stronger current
season) and overforecasting (weaker current season).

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
    if len(df) < 8:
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

    # Step 3: Get last observation
    L = df.iloc[-1]["date"]
    V = float(df.iloc[-1]["admissions"])

    # Step 4: Determine long-lag vs short-lag
    lag_diff = (L - lookup_date).days

    if lag_diff > 42:
        # Long-lag: season-intensity adjustment
        # Step 5a: Last 4 observations
        last4 = df.iloc[-4:]
        c_dates = last4["date"].tolist()
        v_vals = last4["admissions"].tolist()

        # Step 5b: Last-year-equivalent dates
        ci_ly_dates = [d - pd.Timedelta(days=364) for d in c_dates]

        # Step 5c: Find Ei for each ci_ly
        found_count = 0
        has_zero = False
        found_E = []
        for ci_ly in ci_ly_dates:
            E_val, found = find_value_at_date(df, ci_ly, window_days=14)
            if found:
                found_count += 1
                if E_val == 0:
                    has_zero = True
                else:
                    found_E.append(E_val)

        # Step 5d/e
        if found_count >= 3 and not has_zero:
            mean_v = sum(v_vals) / len(v_vals)
            mean_E = sum(found_E) / len(found_E)
            season_ratio = mean_v / mean_E
            season_ratio = max(0.5, min(2.0, season_ratio))
            forecast = A * season_ratio
        else:
            forecast = A
    else:
        # Short-lag: parent logic (scaled seasonal analogue with proximity guard)
        L_ly = L - pd.Timedelta(days=364)
        E, found_E = find_value_at_date(df, L_ly, window_days=14)

        if found_E and E > 0:
            proximity_days = abs((L_ly - lookup_date).days)
            if proximity_days <= 42:
                scale = V / E
                scale = max(0.2, min(5.0, scale))
                forecast = A * scale
            else:
                forecast = A
        else:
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
