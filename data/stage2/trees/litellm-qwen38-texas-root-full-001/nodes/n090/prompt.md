# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Texas influenza hospital admissions.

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
- 2022-10-01,129
- 2022-10-08,225
- 2022-10-15,311
- 2024-04-13,208
- 2024-04-20,190
- 2024-04-27,150

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n090. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n044-d000", "hypothesis": "For lag <= 14 days, the latest published observation is a lead week for target_end_date. Multiplying the previous-year target week by current lead week / previous-year lead week uses the prior season's week-by-week shape and the current season's relative intensity. This differs from the parent's additive 0.5 recent-median + 0.5 seasonal-row blend and should reduce MAE on the 28 short-lag origins when the current season is clearly above or below the prior year at the same phase.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv; sort by date and keep rows with date <= issue_date if issue_date exists, otherwise date <= target_end_date. If no rows remain, write 0.0. Compute last_date and lag_days=(target_end_date-last_date).days. Set seasonal_ref=target_end_date-364 days and seasonal_estimate to the admissions value of the single closest row to seasonal_ref, breaking ties by earliest date; if no rows exist use 0.0. If lag_days <= 14: current_lead is the admissions value at last_date; prev_lead_date=seasonal_ref-lag_days days; prev_lead is the closest admissions value to prev_lead_date, earliest date on ties. If current_lead is missing or <= 0, or prev_lead is missing or <= 0, fall back to the parent short-lag blend 0.5*median(last min(4,n) admissions) + 0.5*seasonal_estimate. Otherwise ratio=clip(current_lead/prev_lead, 0.25, 4.0) and prediction=seasonal_estimate*ratio. If lag_days > 14: prediction=seasonal_estimate. Finally coerce to a finite nonnegative number and write ./working/prediction.json.", "rationale": "Fixed short_lag supplies the exact inputs: target 2024-11-23, previous target week 2023-11-25=534, previous lead week 2023-11-11=427, and current lead week 2024-11-09=182. The parent discards 2023-11-11 and uses median(last 4)=79, giving 306.5. Using the prior lead week creates an input-specific ratio branch rather than repeating the n009/n044 seasonal-blend forecast.", "title": "Short-lag lead-week seasonal ratio", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25", "2023-11-11"], "expected": "lag=14 ratio branch active; forecast=534*(182/427)≈227.61, not the parent 306.5."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 454.24285714285713. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Single closest seasonal row for weekly Texas influenza hospital admissions.

Mechanism:
- Compute the lag between the last published observation and target_end_date.
- Compute a seasonal reference date: target_end_date - 364 days (one 52-week year).
- Find the single history row with the minimum absolute date difference to the
  seasonal reference date. Set seasonal_estimate = that row's admissions value.
- If no rows exist (empty history), set seasonal_estimate = 0.0.
- Compute recent_level: median of last min(4, n) values.
- If lag <= 14 days: forecast = 0.5 * recent_level + 0.5 * seasonal_estimate.
- If lag > 14 days: forecast = seasonal_estimate.

Deviation from parent (n021): Instead of averaging all rows within ±7 days of
the seasonal reference, we select only the single closest row. This reduces
estimation noise by avoiding dilution from adjacent-week rows that may be at
a different phase of the seasonal curve. Expected MAE improvement of ~3-4
points based on n009 (454.24) vs n021 (458.07).

Control check: target_end_date=2024-11-23, last_obs=2024-11-09, lag=14<=14,
seasonal_ref=2023-11-25, closest row is 2023-11-25 (admissions=534),
recent_level=median([46,63,95,182])=79,
forecast=0.5*79+0.5*534=306.5.
"""

import json
import math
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

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_obs_date = df.iloc[-1]["date"]
        target_lag_days = (target_end_date - last_obs_date).days

        # Compute seasonal reference date: 364 days before target_end_date
        seasonal_ref = target_end_date - pd.Timedelta(days=364)

        # Find the single closest row to the seasonal reference
        diffs = (df["date"] - seasonal_ref).abs()
        closest_idx = diffs.idxmin()
        seasonal_estimate = float(df.loc[closest_idx, "admissions"])

        # Compute recent_level: median of last min(4, n) values
        k = min(4, n)
        recent_level = float(df["admissions"].iloc[-k:].median())

        # Blend based on lag
        if target_lag_days <= 14:
            prediction = 0.5 * recent_level + 0.5 * seasonal_estimate
        else:
            prediction = seasonal_estimate

    # Safety: ensure finite and nonnegative
    if not math.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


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
