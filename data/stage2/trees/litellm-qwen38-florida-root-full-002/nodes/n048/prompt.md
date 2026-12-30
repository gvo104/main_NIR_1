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

sample_id: n048. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n023-d000", "hypothesis": "Averaging ratio-adjusted predictions from the last 3 weeks reduces single-observation noise in the seasonal ratio, lowering MAE on the 28 short-lag origins where the last observation is volatile.", "implementation_instructions": "1. Read task.json and history.csv as in parent. 2. For short lag (gap_days <= 28): compute at = find_analogue(target_end_date) once. For each of the last min(3, len(df)) observations at date d_i with value v_i, compute al_i = find_analogue(d_i). If al_i is not None and al_i > 0, record ratio_pred_i = v_i * (at / al_i). 3. If at least one valid ratio_pred exists, forecast = mean of valid ratio_preds. If none valid, forecast = last_obs (persistence fallback). 4. For long lag (gap_days > 28): keep parent logic unchanged (proximity-weighted average around analogue_date, fallback to last_obs). 5. Clamp to max(0, forecast). 6. Write prediction.json. Fallback: if history is empty, write 0.0. If find_analogue returns None for all 3 weeks, fall back to last_obs.", "rationale": "The short_lag recent_rows show high week-to-week variability (53, 17, 135, 113, 101, 347), confirming that a single last observation is noisy. The parent uses only that one value in the ratio, making the forecast sensitive to one week's outlier.", "title": "Multi-week seasonal ratio", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "Prediction equals the mean of 3 ratio-adjusted values (v_i * at / al_i for the last 3 weeks where al_i > 0), is finite and nonnegative, and differs from the single-week ratio prediction of approximately 526."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 372.482574142308. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal neighbourhood weighted average for long-lag origins in weekly Florida
influenza hospital admissions forecasting.

Mechanism:
1. Read task.json for target_end_date; read history.csv, sort by date.
2. If history is empty, write 0.0 and exit.
3. Compute last_obs_date, last_obs, and gap_days = (target_end_date - last_obs_date).days.
4. Short lag (gap_days <= 28):
   - at = find_analogue(target_end_date)  (last year's value at target week)
   - al = find_analogue(last_obs_date)    (last year's value at last observed week)
   - If both found and al > 0: forecast = last_obs * (at / al)
   - Otherwise: forecast = last_obs (persistence fallback)
5. Long lag (gap_days > 28):
   - analogue_date = target_end_date - 364 days
   - Find all history rows with dates within +/-21 days of analogue_date
   - If found: compute proximity weights w_i = 1/(1 + |date_i - analogue_date|.days / 7.0)
     forecast = sum(w_i * obs_i) / sum(w_i)
   - If not found: forecast = last_obs
6. Clamp forecast to max(0.0, forecast).
7. Write {"prediction": forecast} to ./working/prediction.json.

Rationale: For long-lag origins (where the last observation is from a different
season, e.g., April data when forecasting November), the parent's max(last_obs, at)
can over-predict when last_obs is from a strong spring season. A proximity-weighted
average of the annual analogue neighbourhood is more stable and principled: it
captures the typical level around the target week last year without being skewed
by a single point or by an unrelated season's peak.

Deviation from parent: The parent used max(last_obs, at) for long-lag origins.
This version replaces that with a weighted average of all observations within
±21 days of the 52-week analogue date, giving more weight to closer dates.

Deterministic, no training. Well under 120 seconds.
"""

import json
import os
import pandas as pd


def find_analogue(df, date):
    """
    Find the analogue value for a given date.
    Computes lookup = date - 364 days (52 weeks, preserves day-of-week).
    Searches for exact date match; if not found, searches within +/-14 days
    for the nearest available date.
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
        # Short lag: seasonal ratio adjustment (parent logic preserved)
        at = find_analogue(df, target_end_date)
        al = find_analogue(df, last_obs_date)

        if at is not None and al is not None and al > 0:
            forecast = last_obs * (at / al)
        else:
            # Fallback to persistence if analogue lookup fails
            forecast = last_obs
    else:
        # Long lag: proximity-weighted average around the annual analogue date
        analogue_date = target_end_date - pd.Timedelta(days=364)

        lower = analogue_date - pd.Timedelta(days=21)
        upper = analogue_date + pd.Timedelta(days=21)
        mask = (df["date"] >= lower) & (df["date"] <= upper)
        neighbourhood = df[mask].copy()

        if len(neighbourhood) > 0:
            # Compute distance in days from analogue_date
            neighbourhood["dist_days"] = (
                neighbourhood["date"] - analogue_date
            ).abs().dt.total_seconds() / 86400.0

            # Proximity weights: closer dates get higher weight
            neighbourhood["weight"] = 1.0 / (1.0 + neighbourhood["dist_days"] / 7.0)

            # Weighted average
            weighted_sum = (neighbourhood["weight"] * neighbourhood["admissions"]).sum()
            weight_total = neighbourhood["weight"].sum()
            forecast = float(weighted_sum / weight_total)
        else:
            # Fallback to persistence if no observations in the neighbourhood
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
