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

sample_id: n004. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n001-d000", "hypothesis": "When the last observation is within 28 days of the target, the mean of the last 3 weeks captures the current level far better than a 52-week-old analogue. For longer lags the annual analogue remains appropriate. This should substantially reduce MAE on the 28 short-lag origins.", "implementation_instructions": "1. Read task.json to get target_end_date; read history.csv with parse_dates on 'date'. 2. Compute last_date = df['date'].max(); lag_days = (target_end_date - last_date).days. 3. If lag_days <= 28: take the last 3 rows (or fewer if history has <3 rows) and set forecast = mean of their admissions. 4. If lag_days > 28: compute ref_date = target_end_date - 364 days; find the row with date closest to ref_date within ±14 days; forecast = that row's admissions. Fallback if no row within ±14 days: median of all rows in the same calendar month/year as ref_date; if still none, overall median. 5. Clip forecast to >= 0; if not finite, set to 0. 6. Write {'prediction': forecast} to ./working/prediction.json.", "rationale": "The persistence baseline (MAE 370.46) outperforms the annual analogue (MAE 532.71) overall, and 28 of 35 validation origins have only a 14-day lag where the last observation is just one week before the target—information the parent entirely discards.", "title": "Lag-aware recent/seasonal hybrid", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "Lag is 14 days (≤28), so the recent-data branch is taken; forecast = mean of last 3 weeks = (55+15+7)/3 ≈ 25.67, not the annual analogue value."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 7}, {"date": "2024-10-12", "admissions": 0}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 7}, {"date": "2024-11-02", "admissions": 15}, {"date": "2024-11-09", "admissions": 55}], "calendar_rows": [{"date": "2023-11-25", "admissions": 178}, {"date": "2023-11-11", "admissions": 88}]}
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
