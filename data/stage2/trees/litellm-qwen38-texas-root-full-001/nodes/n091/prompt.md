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

sample_id: n091. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n044-d001", "hypothesis": "For lag > 14 days, the latest observation is far before target, often a spring endpoint while target is fall/winter. Scaling the previous-year target week by current endpoint / previous endpoint at the same calendar position uses year-over-year seasonal intensity information the parent discards. Expected effect: lower MAE on the 7 long-lag origins when the recent season's endpoint is systematically stronger or weaker than the prior year, and predictions vary by input-specific spring ratio rather than repeating the parent's unchanged seasonal lookup.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv; sort by date and keep rows with date <= issue_date if issue_date exists, otherwise date <= target_end_date. If no rows remain, write 0.0. Compute last_date, lag_days=(target_end_date-last_date).days, seasonal_ref=target_end_date-364 days, and seasonal_estimate as the closest admissions value to seasonal_ref, earliest date on ties, else 0.0. If lag_days > 14: current_anchor is the admissions value at last_date; prev_anchor_date=last_date-364 days; prev_anchor is the closest admissions value to prev_anchor_date, earliest date on ties. If current_anchor is missing or <= 0, or prev_anchor is missing or <= 0, fall back to prediction=seasonal_estimate. Otherwise ratio=clip(current_anchor/prev_anchor, 0.25, 4.0) and prediction=seasonal_estimate*ratio. If lag_days <= 14: retain the parent short-lag blend 0.5*median(last min(4,n) admissions) + 0.5*seasonal_estimate. Finally coerce to a finite nonnegative number and write ./working/prediction.json.", "rationale": "Fixed long_lag shows target 2024-11-16, seasonal row 2023-11-18=373, current endpoint 2024-04-27=150, and previous endpoint 2023-04-29=110. The parent uses only 373; the 150/110≈1.364 ratio is an input-specific seasonal-intensity signal available at the measured long lead time.", "title": "Long-lag spring seasonal-intensity ratio", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-04-29", "2023-11-18"], "expected": "lag=203 ratio branch active; forecast=373*(150/110)≈508.64, not the parent 373."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 339}, {"date": "2024-03-30", "admissions": 301}, {"date": "2024-04-06", "admissions": 247}, {"date": "2024-04-13", "admissions": 208}, {"date": "2024-04-20", "admissions": 190}, {"date": "2024-04-27", "admissions": 150}], "calendar_rows": [{"date": "2023-11-18", "admissions": 373}, {"date": "2023-04-29", "admissions": 110}]}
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
