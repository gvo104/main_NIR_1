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

sample_id: n047. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n022-d001", "hypothesis": "For long-lag origins (gap > 28 days), the last observation is from a different seasonal phase (late spring) and is not a reliable indicator of the target season (autumn). The annual analogue is the most relevant predictor. Using max(last_obs, at) can over-predict when the spring value exceeds the autumn analogue, since the spring level has no direct relevance to the November forecast.", "implementation_instructions": "1. Read task.json for target_end_date; read history.csv, sort by date. 2. If history empty, write 0.0 and exit. 3. Compute last_obs_date, last_obs, gap_days. 4. Helper find_analogue(date): lookup = date - 364 days; search exact match, else nearest within +/-14 days; return value or None. 5. If gap_days <= 28 (short-lag, unchanged from parent): at = find_analogue(target_end_date); collect ratios from last min(8,len(df)) weeks where al_i > 0; if at not None and >=2 valid ratios: forecast = at * median(ratios); elif at not None and 1 valid ratio: forecast = last_obs*(at/al); else: forecast = last_obs. 6. If gap_days > 28 (long-lag, CHANGED): at = find_analogue(target_end_date). If at is not None: forecast = at (use analogue directly, do NOT take max with last_obs). Else: forecast = last_obs. 7. Clamp forecast to max(0.0, forecast). 8. Write {\"prediction\": forecast} to ./working/prediction.json. Fallback: if no analogue found for target, fall back to last_obs (persistence).", "rationale": "In the long_lag case, last_obs=266 (2024-04-27, end of flu season) is from a completely different seasonal phase than the target (2024-11-16, start of flu season); the spring value should not floor the November forecast.", "title": "Analogue-only for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2024-04-20", "2024-04-13"], "expected": "Enters long-lag branch (gap=203>28); forecast = at = 652 (from 2023-11-18) used directly, not max(last_obs=266, at=652); in this case both yield 652 but the branch differs when at < last_obs"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 645.3303549139274. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Median multi-week YoY scale for short-lag forecasting of weekly Florida influenza hospital admissions.

Mechanism:
1. Read task.json for target_end_date; read history.csv, sort by date.
2. If history is empty, write 0.0 and exit.
3. Compute last_obs_date, last_obs, and gap_days = (target_end_date - last_obs_date).days.
4. Helper find_analogue(date): compute lookup = date - 364 days (52 weeks, preserves day-of-week).
   Search history for exact date match; if not found, search within +/-14 days for nearest.
   Return admissions value or None.
5. Short lag (gap_days <= 28):
   - at = find_analogue(target_end_date)  (last year's value at target week)
   - For each of the last min(8, len(df)) weeks in history, compute al_i = find_analogue(date_i).
   - For weeks where al_i is not None and al_i > 0, compute r_i = obs_i / al_i.
   - If at is not None and len(valid_ratios) >= 2: scale = median(valid_ratios); forecast = at * scale.
   - If at is not None and len(valid_ratios) == 1: forecast = last_obs * (at / al) [parent fallback].
   - If at is None or no valid ratios: forecast = last_obs.
6. Long lag (gap_days > 28):
   - at = find_analogue(target_end_date)
   - If at is not None: forecast = max(last_obs, at)
   - Otherwise: forecast = last_obs
7. Clamp forecast to max(0.0, forecast).
8. Write {"prediction": forecast} to ./working/prediction.json.

Rationale: The parent computes forecast = last_obs * (at/al) using a single ratio from the most
recent week. When al is small (early/late season), this ratio is highly variable. Using the
median of up to 8 recent week-over-year ratios stabilizes the seasonal adjustment factor,
reducing sensitivity to a single noisy observation.

Deterministic, no training. Well under 120 seconds.
"""

import json
import os
import numpy as np
import pandas as pd


def find_analogue(df, date):
    """
    Find the analogue value for a given date.
    Computes lookup = date - 364 days (52 weeks, preserves day-of-week),
    then searches for exact match or nearest within +/-14 days.
    Returns the admissions value as float, or None if no match found.
    """
    lookup = date - pd.Timedelta(days=364)

    # Primary: exact date match
    exact = df[df["date"] == lookup]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"])

    # Fallback: search +/-14 days for nearest available date
    lower = lookup - pd.Timedelta(days=14)
    upper = lookup + pd.Timedelta(days=14)
    mask = (df["date"] >= lower) & (df["date"] <= upper)
    candidates = df[mask].copy()

    if len(candidates) > 0:
        candidates["distance"] = (candidates["date"] - lookup).abs()
        candidates = candidates.sort_values("distance")
        return float(candidates.iloc[0]["admissions"])

    return None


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

    # Compute gap between last observation and target
    last_obs_date = df.iloc[-1]["date"]
    last_obs = float(df.iloc[-1]["admissions"])
    gap_days = (target_end_date - last_obs_date).days

    if gap_days <= 28:
        # Short lag: median multi-week YoY scale
        at = find_analogue(df, target_end_date)

        # Collect ratios from the last min(8, len(df)) weeks
        n_weeks = min(8, len(df))
        recent = df.iloc[-n_weeks:]

        valid_ratios = []
        for _, row in recent.iterrows():
            al_i = find_analogue(df, row["date"])
            if al_i is not None and al_i > 0:
                r_i = float(row["admissions"]) / al_i
                valid_ratios.append(r_i)

        if at is not None and len(valid_ratios) >= 2:
            scale = float(np.median(valid_ratios))
            forecast = at * scale
        elif at is not None and len(valid_ratios) == 1:
            # Parent fallback: single ratio from last observed week
            al = find_analogue(df, last_obs_date)
            if al is not None and al > 0:
                forecast = last_obs * (at / al)
            else:
                forecast = last_obs
        else:
            # No analogue for target or insufficient ratios: persistence
            forecast = last_obs
    else:
        # Long lag: max of persistence and annual analogue
        at = find_analogue(df, target_end_date)

        if at is not None:
            forecast = max(last_obs, at)
        else:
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
