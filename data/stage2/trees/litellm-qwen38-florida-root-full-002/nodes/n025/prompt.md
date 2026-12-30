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

sample_id: n025. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n011-d001", "hypothesis": "For short-lag origins (gap <= 28 days), blending the last two observations (70% most recent, 30% prior week) reduces the impact of single-week spikes or dips while preserving the strong persistence signal. Expected to slightly reduce MAE on the 28 short-lag origins when the most recent week deviates from the prior week.", "implementation_instructions": "1. Read ./input/task.json for target_end_date; read ./input/history.csv, parse dates, sort by date. 2. If history is empty, write {\"prediction\": 0.0} and exit. 3. Compute last_obs_date, last_obs, gap_days = (target_end_date - last_obs_date).days. 4. If gap_days <= 28 and n >= 2: forecast = 0.7 * last_obs + 0.3 * second_last_obs. 5. If gap_days <= 28 and n == 1: forecast = last_obs. 6. If gap_days > 28: forecast = mean of last min(8, n) observations (same as direction 1 long-lag logic). 7. Fallback for zero denominators: n==0 handled in step 2; n==1 handled in step 5. 8. Clamp forecast to max(0.0, forecast). 9. Write {\"prediction\": forecast} to ./working/prediction.json.", "rationale": "The short_lag recent rows show 53, 17, 135, 113, 101, 347 — the last week (347) is a 3.4x spike over the prior week (101). Pure persistence forecasts 347, which may overestimate if the spike is transient (e.g., a reporting artifact or short outbreak surge). A 70/30 blend gives 273.2, a more conservative estimate that partially hedges against the spike while still being dominated by the most recent observation.", "title": "Two-week blend for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-02", "2024-11-09"], "expected": "Forecast equals 0.7*347 + 0.3*101 = 242.9 + 30.3 = 273.2, not 347 as pure persistence would give."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 419.0285714285714. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Max(persistence, analogue) for long-lag origins: weekly Florida influenza hospital admissions.

Mechanism:
1. Read task.json for target_end_date; read history.csv, sort by date.
2. If history empty, write 0.0 and exit.
3. Compute last_obs_date, last_obs, gap_days = (target_end_date - last_obs_date).days.
4. If gap_days <= 28: forecast = last_obs (persistence, unchanged from parent).
5. If gap_days > 28:
   a) lookup_date = target_end_date - 364 days (preserves Saturday).
   b) Search history for exact date match on lookup_date.
   c) If not found, search within +/-14 days for nearest date.
   d) If found: forecast = max(last_obs, found_admissions).
   e) If not found: forecast = last_obs (persistence fallback).
6. Clamp forecast to max(0.0, forecast).
7. Write {"prediction": forecast} to ./working/prediction.json.

Rationale:
The parent's pure-analogue strategy for long-lag origins makes overall MAE worse
than baseline (416.54 vs 407.74), meaning the analogue sometimes underestimates
the target. Taking max(persistence, analogue) captures the seasonal peak when
the annual analogue is higher (e.g., spring value 266 predicting November peak 652),
while never going below the most recent observation. This repairs the long-lag
component without risking short-lag performance (which is unchanged).

Deviation from parent: The parent used the raw analogue value (or median fallback)
for long-lag cases. This implementation uses max(last_obs, analogue) so the
forecast is floored at the most recent observation, preventing underestimation
when the analogue is lower than current levels.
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
    last_obs = float(df.iloc[-1]["admissions"])
    gap_days = (target_end_date - last_obs_date).days

    if gap_days <= 28:
        # Short lag: use persistence (last observation)
        forecast = last_obs
    else:
        # Long lag: use max(persistence, annual analogue)
        lookup_date = target_end_date - pd.Timedelta(days=364)

        # Primary: exact date match
        exact_match = df[df["date"] == lookup_date]

        if len(exact_match) > 0:
            analogue = float(exact_match.iloc[0]["admissions"])
            forecast = max(last_obs, analogue)
        else:
            # Fallback: search +/-14 days for nearest available date
            lower = lookup_date - pd.Timedelta(days=14)
            upper = lookup_date + pd.Timedelta(days=14)
            mask = (df["date"] >= lower) & (df["date"] <= upper)
            candidates = df[mask].copy()

            if len(candidates) > 0:
                candidates["distance"] = (candidates["date"] - lookup_date).abs()
                candidates = candidates.sort_values("distance")
                analogue = float(candidates.iloc[0]["admissions"])
                forecast = max(last_obs, analogue)
            else:
                # No analogue found within search window: use persistence
                forecast = last_obs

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
