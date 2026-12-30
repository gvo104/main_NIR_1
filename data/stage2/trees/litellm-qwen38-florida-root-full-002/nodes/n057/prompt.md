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

sample_id: n057. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n027-d001", "hypothesis": "A parametric seasonal model (Holt-Winters, period=52) learns the seasonal shape and evolving level from all available data in one coherent fit. For the 28 short-lag origins it adapts to the current trajectory without ad-hoc scaling rules; for long-lag origins it projects the learned seasonal pattern forward. This mechanism is fundamentally different from the lookup-based analogue and may capture dynamics (trend, level shifts) that the parent discards.", "implementation_instructions": "1. Read history.csv, sort by date. Parse dates.\n2. Reindex to a complete weekly series (Sat-to-Sat) from the first to the last date. Fill any gaps with linear interpolation; if interpolation is not possible, forward-fill then back-fill.\n3. Fit statsmodels.tsa.holtwinters.ExponentialSmoothing with:\n   - trend='add', seasonal='add', seasonal_periods=52, initialization_method='estimated'\n   - If the fit fails or produces NaN, retry with trend='mul', seasonal='mul'.\n   - If that also fails, fall back to the median of the last min(52, len(df)) observations.\n4. Generate a forecast from last_obs_date to target_end_date (inclusive). Take the value at target_end_date.\n5. If target_end_date is beyond the forecast range (should not happen), use the last forecast value.\n6. Clamp to max(0, forecast).\n7. Fallback: if all model attempts fail, use the median of all observations. If df is empty, forecast = 0.\n8. Ensure determinism: set random_state where applicable; the model is deterministic given the same inputs.", "rationale": "The parent relies on exact date lookups and a single-ratio scaling factor, which is brittle when the epidemic trajectory changes (e.g., the jump from 101 to 347 in the short_lag case). A parametric model smooths this noise and uses all 83-138 observations to estimate the seasonal pattern, rather than depending on one or two lookup values.", "title": "Holt-Winters seasonal ETS model", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2024-04-20", "2024-04-13"], "expected": "forecast is a finite nonnegative number; the model extrapolates ~29 weeks using a learned 52-week seasonal pattern fitted on 83 rows, and the output branch is the successful model fit (not the median fallback)."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}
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
