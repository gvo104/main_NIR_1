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

sample_id: n011. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n004-d001", "hypothesis": "For long-lag origins where the last observation is 4-9 months stale (spring value predicting November), taking max(persistence, analogue) captures the seasonal peak when the annual analogue is higher while never going below the most recent observation. This repairs the parent's failing long-lag component without risking the short-lag performance.", "implementation_instructions": "1. Read ./input/task.json for target_end_date; read ./input/history.csv, sort by date. 2. If history empty, write 0.0 and exit. 3. Compute last_obs_date = last row date, last_obs = last row admissions, gap_days = (target_end_date - last_obs_date).days. 4. If gap_days <= 28: forecast = last_obs (persistence, unchanged from baseline). 5. If gap_days > 28: a) lookup = target_end_date - 364 days; b) search history for exact match on lookup date; c) if not found, search within +/-14 days for nearest date; d) if found: forecast = max(last_obs, found_admissions); e) if not found: forecast = last_obs. 6. forecast = max(0.0, forecast). 7. Write {\"prediction\": forecast} to ./working/prediction.json. Fallback: if no analogue date found within search window, use persistence (last_obs). This preserves the parent's interface and intended seasonal method while adding a floor.", "rationale": "The parent's pure-analogue strategy for long-lag origins makes overall MAE worse than baseline (416.54 vs 407.74), meaning the analogue sometimes underestimates. The long_lag case shows persistence=266 (2024-04-27, April) vs analogue=652 (2023-11-18, November), where max correctly selects 652 to reflect the seasonal peak. For origins where the analogue is lower than persistence, max retains the persistence value, avoiding the parent's underestimation.", "title": "Max(persistence, analogue) for long-lag only", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18"], "expected": "Max branch selects analogue: forecast = max(266, 652) = 652, matching the 2023-11-18 calendar_row value"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 416.54285714285714. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Lag-adaptive persistence/analogue switch for weekly Florida influenza hospital admissions.

Mechanism:
1. Compute gap_days = (target_end_date - last_observation_date).days.
2. If gap_days <= 28 (short lag, last observation is within ~4 weeks of target):
   forecast = last observation's admissions (persistence).
3. If gap_days > 28 (long lag, significant gap between last obs and target):
   Compute lookup_date = target_end_date - 364 days (52 weeks, preserves Saturday).
   Search history for exact date match. If found, use that value.
   If not found, search ±14 days for nearest available date and use its value.
   If still not found, use median of all history admissions.
4. Clamp forecast to max(0, forecast).

Rationale: For 28 of 35 origins the gap is only 14 days, meaning the last
observation is just 1 week before the target. In that regime, the most recent
value is a far better predictor than the same-week-last-year value. For the
7 long-lag origins (up to 203 days gap), the annual analogue is the best
available signal since recent values are too stale.

Deterministic, no training. Well under 120 seconds.
"""

import json
import os
import pandas as pd


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback: if history is empty, write 0.0
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Compute gap: days between last observation and target_end_date
    last_obs_date = df.iloc[-1]["date"]
    gap_days = (target_end_date - last_obs_date).days

    if gap_days <= 28:
        # Short lag: use persistence (last observation)
        forecast = float(df.iloc[-1]["admissions"])
    else:
        # Long lag: use annual analogue
        lookup_date = target_end_date - pd.Timedelta(days=364)

        # Primary: exact date match
        exact_match = df[df["date"] == lookup_date]

        if len(exact_match) > 0:
            forecast = float(exact_match.iloc[0]["admissions"])
        else:
            # Fallback 1: search ±14 days for nearest available date
            lower = lookup_date - pd.Timedelta(days=14)
            upper = lookup_date + pd.Timedelta(days=14)
            mask = (df["date"] >= lower) & (df["date"] <= upper)
            candidates = df[mask].copy()

            if len(candidates) > 0:
                candidates["distance"] = (candidates["date"] - lookup_date).abs()
                candidates = candidates.sort_values("distance")
                forecast = float(candidates.iloc[0]["admissions"])
            else:
                # Fallback 2: median of all history values
                forecast = float(df["admissions"].median())

    # Ensure nonnegative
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
