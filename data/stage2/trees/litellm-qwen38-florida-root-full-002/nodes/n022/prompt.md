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

sample_id: n022. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n010-d000", "hypothesis": "Using the median of week-over-year ratios from the last 8 weeks (where analogues exist) reduces sensitivity to a single noisy ratio, particularly when al is small. Expected to reduce MAE on the 28 short-lag origins by stabilizing the seasonal adjustment factor.", "implementation_instructions": "1. Read task.json and history.csv as in parent. 2. Compute gap_days. If gap_days <= 28 (short-lag): (a) at = find_analogue(target_end_date). (b) For each of the last min(8, len(df)) weeks in history, compute al_i = find_analogue(date_i). (c) For weeks where al_i is not None and al_i > 0, compute r_i = obs_i / al_i. (d) If at is not None and len(valid_ratios) >= 2: scale = median(valid_ratios); forecast = at * scale. (e) If at is not None and len(valid_ratios) == 1: forecast = last_obs * (at / al) [parent fallback]. (f) If at is None or no valid ratios: forecast = last_obs. 3. If gap_days > 28 (long-lag): keep parent logic (max(last_obs, at) with fallback to last_obs). 4. Clamp to max(0, forecast). 5. Write prediction.json. Fallback: if history empty, write 0.0. Deterministic, no training.", "rationale": "The parent computes forecast = last_obs * (at/al) using a single ratio. When al is small (early/late season), this ratio is highly variable. The short_lag case shows last_obs=347 with al=462 (ratio 0.751), but earlier weeks like 2024-10-12 (admissions=17) would have very different ratios, indicating the single-week ratio can be unstable.", "title": "Median multi-week YoY scale for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2023-11-25"], "expected": "forecast equals at * median(ratios) where at=701 (analogue of 2024-11-23 is 2023-11-25) and ratios include 347/462 from 2024-11-09; result should be positive and within [300, 800]"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 373.3058824129848. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal ratio persistence with max-blend fallback for weekly Florida influenza hospital admissions.

Mechanism:
1. Read task.json for target_end_date; read history.csv, sort by date.
2. If history is empty, write 0.0 and exit.
3. Compute last_obs_date, last_obs, and gap_days = (target_end_date - last_obs_date).days.
4. Helper find_analogue(date): compute lookup = date - 364 days (52 weeks, preserves day-of-week).
   Search history for exact date match; if not found, search within +/-14 days for nearest.
   Return admissions value or None.
5. Short lag (gap_days <= 28):
   - at = find_analogue(target_end_date)  (last year's value at target week)
   - al = find_analogue(last_obs_date)    (last year's value at last observed week)
   - If both found and al > 0: forecast = last_obs * (at / al)
   - Otherwise: forecast = last_obs (persistence fallback)
6. Long lag (gap_days > 28):
   - at = find_analogue(target_end_date)
   - If at is not None: forecast = max(last_obs, at)
   - Otherwise: forecast = last_obs
7. Clamp forecast to max(0.0, forecast).
8. Write {"prediction": forecast} to ./working/prediction.json.

Rationale: For short-lag origins the seasonal ratio (at/al) captures the
inter-seasonal trend between the last observed week and the target week
relative to last year, adjusting the recent level appropriately. For long-lag
origins, max(last_obs, at) ensures the forecast never underestimates the
seasonal peak while still using the most recent information as a floor.

Deviation from parent: The parent used pure persistence for short lag and
pure analogue for long lag. This version enriches short-lag predictions with
the YoY seasonal ratio and uses a max-blend for long-lag to avoid
under-prediction during peak season.

Deterministic, no training. Well under 120 seconds.
"""

import json
import os
import pandas as pd


def find_analogue(df, date):
    """
    Find the analogue value for a given date.
    Computes lookup = date - 364 days, then searches for exact match
    or nearest within +/-14 days.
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
        # Short lag: seasonal ratio adjustment
        at = find_analogue(df, target_end_date)
        al = find_analogue(df, last_obs_date)

        if at is not None and al is not None and al > 0:
            forecast = last_obs * (at / al)
        else:
            # Fallback to persistence if analogue lookup fails
            forecast = last_obs
    else:
        # Long lag: max of persistence and annual analogue
        at = find_analogue(df, target_end_date)

        if at is not None:
            forecast = max(last_obs, at)
        else:
            # Fallback to persistence if analogue not found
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
