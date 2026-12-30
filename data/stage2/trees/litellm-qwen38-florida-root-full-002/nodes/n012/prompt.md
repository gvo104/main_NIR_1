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

sample_id: n012. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n005-d000", "hypothesis": "The parent's single-observation ratio V/E is high-variance when the last observation is an outlier (e.g., 347 after a run of 53-135). Using a recency-weighted mean of the last 3 YoY ratios reduces scale variance and should lower MAE on short-lag origins (28/35) where the guard passes.", "implementation_instructions": "1. Read task.json and history.csv as in parent. 2. Compute lookup_date = target_end_date - 364 days. 3. Find annual analogue A at lookup_date (exact, then ±14-day nearest, then median fallback). 4. For the last 3 observations (dates d1>d2>d3, values v1>v2>v3), compute each one's last-year-equivalent date di_ly = di - 364 days. 5. For each di_ly, find value Ei in history using find_value_at_date with window_days=14. 6. For each i where Ei is found and Ei > 0, compute ratio_i = vi / Ei. 7. If at least 2 ratios are available: scale = (0.5*ratio_1 + 0.3*ratio_2 + 0.2*ratio_3) / (sum of available weights), clamped to [0.2, 5.0]. If only 1 ratio: use it directly. If 0 ratios: forecast = A. 8. Apply seasonal-proximity guard: the most recent di_ly must be within 42 days of lookup_date; otherwise forecast = A. 9. forecast = A * scale, clamped to max(0, forecast). 10. Write to ./working/prediction.json. Fallback: if fewer than 2 ratios available, fall back to parent's single-ratio logic. If no ratios at all, use raw A.", "rationale": "In the short_lag case, recent values are 53, 17, 135, 113, 101, 347. The last value 347 is 3x the prior three-week average (~90), so the single-ratio scale (347/462≈0.75) is inflated relative to what the 3-observation mean ratio would produce (~0.4-0.5 range), likely overforecasting the target week.", "title": "Multi-observation recency-weighted scale factor", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "Scale is weighted mean of 3 ratios (347/E1, 101/E2, 113/E3) rather than single 347/E1; since 101 and 113 are well below 347, the multi-obs scale is lower than the parent's single-ratio scale, yielding a forecast below the parent's ~526."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}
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
