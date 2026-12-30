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

sample_id: n013. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n005-d001", "hypothesis": "For long-lag origins (161-203 day gap, 7/35) the parent uses the raw annual analogue, discarding the current season's trajectory. Comparing the current season's recent 4-week average to the same calendar window last year provides a season-intensity ratio that can mildly adjust the analogue, capturing year-over-year epidemic strength differences.", "implementation_instructions": "1. Read task.json and history.csv. 2. Compute lookup_date = target_end_date - 364 days. 3. Find annual analogue A at lookup_date (exact, ±14-day nearest, median fallback). 4. Determine if this is a long-lag origin: let L = last observation date. If (L - lookup_date).days > 42, proceed with season-intensity adjustment; otherwise use parent logic. 5. Define current_season_window: the last 4 observations in history (dates c1..c4, values v1..v4). 6. Compute their last-year-equivalent dates: ci_ly = ci - 364 days. 7. For each ci_ly, find value Ei in history (exact, ±14-day nearest). 8. If at least 3 of the 4 Ei values are found and all > 0: season_ratio = mean(vi) / mean(Ei), clamped to [0.5, 2.0]. 9. forecast = A * season_ratio. 10. If fewer than 3 Ei found or any Ei = 0: forecast = A (raw analogue, same as parent). 11. Clamp forecast to max(0, forecast). 12. Write to ./working/prediction.json. Fallback: if history has fewer than 8 rows, use median of all values as A and skip adjustment.", "rationale": "In the long_lag case, spring 2024 values (428, 404, 314, 328, 243, 266; last-4 avg ≈ 288) are far above the comparable 2023 spring point (2023-04-29 = 137). The raw annual analogue (~652 from 2023-11-18) may underforecast if the 2024 epidemic is generally stronger, or may be fine if seasons are independent. A clamped adjustment hedges both cases.", "title": "Season-intensity ratio adjustment for long-lag origins", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2024-04-13", "2023-04-29"], "expected": "Last-4 observations (328, 243, 266, and one more) have mean ≈ 288; their last-year-equivalents include 2023-04-29=137. The season_ratio = 288/mean(Es) > 1 (likely ~1.5-2.0, clamped to 2.0), so forecast = A * ratio > 652, exceeding the parent's raw-analogue forecast of ~652."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 369.1582030880902. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Scaled seasonal analogue with seasonal-proximity guard for weekly Florida influenza hospital admissions.

Mechanism:
1. Compute lookup_date = target_end_date - 364 days (52 weeks, preserves Saturday).
2. Find the annual analogue value A at lookup_date (exact match, then ±14-day nearest, then median fallback).
3. Find the last observation (date L, value V). Compute L_ly = L - 364 days.
4. Find the value E at L_ly in history (exact match, then ±14-day nearest).
5. If E is found and |L_ly - lookup_date| ≤ 42 days and E > 0:
   scale = V / E, clamped to [0.2, 5.0]; forecast = A * scale.
6. Else: forecast = A (raw annual analogue).
7. Clamp forecast to max(0, forecast).

Applicability: Works for both short and long lag regimes. The scaling captures
current epidemic intensity relative to last year at the same calendar point.
The 42-day guard prevents spurious cross-season ratios when the last observation's
last-year-equivalent is far from the lookup date (e.g., long-lag origins where the
last observation is in a different season than the target).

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

    # Step 1: Compute lookup date (52 weeks before target)
    lookup_date = target_end_date - pd.Timedelta(days=364)

    # Step 2: Find annual analogue A
    A, found_A = find_value_at_date(df, lookup_date, window_days=14)

    if not found_A:
        # Fallback: median of all history values
        A = float(df["admissions"].median())

    # Step 3: Get last observation
    L = df.iloc[-1]["date"]
    V = float(df.iloc[-1]["admissions"])

    # Step 4: Compute last-year-equivalent of last observation and find its value
    L_ly = L - pd.Timedelta(days=364)
    E, found_E = find_value_at_date(df, L_ly, window_days=14)

    # Step 5: Apply scaling if conditions met
    if found_E and E > 0:
        # Check seasonal proximity guard: L_ly must be within 42 days of lookup_date
        proximity_days = abs((L_ly - lookup_date).days)
        if proximity_days <= 42:
            scale = V / E
            scale = max(0.2, min(5.0, scale))
            forecast = A * scale
        else:
            forecast = A
    else:
        forecast = A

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
