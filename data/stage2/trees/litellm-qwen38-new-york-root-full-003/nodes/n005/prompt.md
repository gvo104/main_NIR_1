# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly New York influenza hospital admissions.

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
- 2022-10-01,28
- 2022-10-08,38
- 2022-10-15,48
- 2024-04-13,366
- 2024-04-20,217
- 2024-04-27,163

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n005. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n001-d001", "hypothesis": "For long-lag origins, averaging the same calendar-week value across all available years in history (not just last year) reduces variance from year-to-year fluctuation and provides a more stable seasonal baseline. This should improve the 7 long-lag origins where the 2023-24 season was anomalously strong relative to 2022-23.", "implementation_instructions": "1. Read task.json and history.csv as before. 2. Compute lag_days = (target_end_date - df['date'].max()).days. 3. If lag_days <= 28: forecast = mean of last 3 rows (same as Direction 1). 4. If lag_days > 28: for k = 1, 2, 3, … compute ref_k = target_end_date - 364*k days. For each ref_k, find the row in history closest to ref_k within ±14 days. Collect all found admission values. If at least one found: forecast = mean of collected values. If none found: fall back to overall median of history. 5. Clip to >= 0; if not finite, set to 0. 6. Write {'prediction': forecast} to ./working/prediction.json. Note: with 83+ rows spanning ~2 years, at least the k=1 reference will typically be found; k=2 may also be found if history extends back ≥ 728 days from target.", "rationale": "The 2023-24 season peaked at 411 (2024-04-06) while the 2022-23 season was far lower (calendar row 2023-04-29 shows only 37), indicating large season-to-season variation. A single-year analogue inherits all of that noise; a multi-year average smooths it.", "title": "Multi-year seasonal average for long lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2024-04-20", "2024-04-13"], "expected": "Lag is 203 days (>28), so the multi-year seasonal branch is taken. ref_1 = 2023-11-18 (value 123 found); ref_2 = 2022-11-19 (a row exists in history near this date). Forecast = mean of both found values, which differs from 123 alone."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 532.7142857142857. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Annual Analogue (same week last year) forecasting for NY influenza hospital admissions.

Mechanism: Compute ref_date = target_end_date - 364 days. Find the row in history
whose date is closest to ref_date within ±14 days. Forecast = that row's admissions.
Fallback: if no row within ±14 days, use median of all rows in the same calendar
month as ref_date; if still unavailable, use overall median of history. Clip to 0.

Applicability: Most accurate when no recent in-season data exists (long lag) and
a reasonable baseline in short lag. The 364-day offset (52 weeks) preserves the
day-of-week alignment for weekly Saturday-dated observations.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])

    # Compute reference date (same week last year, 364 days = 52 weeks)
    ref_date = target_end_date - pd.Timedelta(days=364)

    # Find closest date within ±14 days of ref_date
    date_diffs = (df["date"] - ref_date).abs()
    mask = date_diffs <= pd.Timedelta(days=14)

    if mask.any():
        # Pick the closest match
        idx = date_diffs[mask].idxmin()
        forecast = float(df.loc[idx, "admissions"])
    else:
        # Fallback 1: median of rows in the same calendar month and year as ref_date
        ref_month = ref_date.month
        ref_year = ref_date.year
        month_mask = (df["date"].dt.month == ref_month) & (
            df["date"].dt.year == ref_year
        )
        if month_mask.any():
            forecast = float(df.loc[month_mask, "admissions"].median())
        else:
            # Fallback 2: overall median of history
            forecast = float(df["admissions"].median())

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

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
