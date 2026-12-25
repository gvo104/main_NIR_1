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

sample_id: n004. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n001-d000", "hypothesis": "For short-lag origins (14 days), the current level (last observed value) is a stronger 1-week-ahead predictor than last year's same-week value; for long-lag origins (>100 days), the seasonal pattern from last year is more informative than a stale peak-season value. A lag-dependent convex blend of persistence and annual analogue should reduce MAE by leveraging the best signal at each staleness level. Expected effect: large improvement on the 28 short-lag origins (where parent's pure analogue underperforms persistence) while retaining seasonal signal for the 7 long-lag origins.", "implementation_instructions": "1. Read ./input/task.json for target_end_date; read ./input/history.csv, parse dates, sort ascending.\n2. Compute last_obs_date = df['date'].iloc[-1]; lag_days = (target_end_date - last_obs_date).days.\n3. persistence = float(df['admissions'].iloc[-1]).\n4. Compute anchor = target_end_date - Timedelta(days=364). Find idx of row with date closest to anchor; annual = float(df['admissions'].iloc[idx]). Fallback: if len(df) < 53, match by ISO week-of-year in a different year (as in parent); if no match, set annual = persistence.\n5. Compute weight w_p: if lag_days <= 28: w_p = 1.0; elif lag_days <= 178: w_p = 1.0 - (lag_days - 28) / 150.0 * 0.8; else: w_p = 0.2.\n6. forecast = w_p * persistence + (1.0 - w_p) * annual.\n7. forecast = max(0.0, forecast). Ensure finite.\n8. Write {'prediction': forecast} to ./working/prediction.json.\n\nRequired inputs: task.json (target_end_date), history.csv (date, admissions).\nFallback: if history has 0 rows, write prediction 0.0. If annual analogue cannot be computed (no prior-year data), set annual = persistence so forecast = persistence regardless of weight.", "rationale": "The persistence baseline (MAE 6332) outperforms the annual analogue parent (MAE 9213) overall, despite persistence being clearly worse for long-lag origins. Since 28 of 35 origins have only 14-day lag, the parent's uniform use of the annual analogue sacrifices the strong short-lag signal (current level) for a weaker one (last year's same week), inflating MAE on the majority of origins.", "title": "Lag-adaptive persistence-analogue blend", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "Lag is 14 days (2024-11-09 to 2024-11-23), triggering w_p=1.0, so forecast equals the last observed value 2516 exactly."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 9213.828571428572. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Annual Analogue forecaster for weekly US influenza hospital admissions.

Mechanism: The influenza season repeats annually with similar timing and magnitude.
The value at the same calendar week in the prior year (target_end_date - 364 days)
is used as the point forecast. 364 days = exactly 52 weeks, preserving day-of-week
alignment (all dates are Saturdays).

Fallback: If history has fewer than 53 rows (cannot reach one year back), use
the closest observation to the same ISO week-of-year in any available year.

Deterministic, no fitting required.
"""

import json
import os
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Compute anchor: exactly one year (52 weeks) before target
    anchor = target_end_date - pd.Timedelta(days=364)

    if len(df) >= 53:
        # Main mechanism: find the observation closest to the anchor date
        date_diffs = (df["date"] - anchor).abs()
        closest_idx = date_diffs.idxmin()
        forecast = float(df.loc[closest_idx, "admissions"])
    else:
        # Fallback for short history: match by ISO week-of-year
        target_iso = target_end_date.isocalendar()
        target_week = int(target_iso[1])
        target_year = int(target_iso[0])

        iso_cal = df["date"].dt.isocalendar()
        df["_iso_week"] = iso_cal["week"].astype(int)
        df["_iso_year"] = iso_cal["year"].astype(int)

        # Find same ISO week in a different year
        candidates = df[
            (df["_iso_week"] == target_week) & (df["_iso_year"] != target_year)
        ]

        if len(candidates) > 0:
            # Use the most recent observation with that week
            candidates = candidates.sort_values("date", ascending=False)
            forecast = float(candidates.iloc[0]["admissions"])
        else:
            # Last resort: closest to anchor regardless
            date_diffs = (df["date"] - anchor).abs()
            closest_idx = date_diffs.idxmin()
            forecast = float(df.loc[closest_idx, "admissions"])

    # Ensure nonnegative and finite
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
