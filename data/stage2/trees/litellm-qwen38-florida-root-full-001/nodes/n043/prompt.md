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

sample_id: n043. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n020-d001", "hypothesis": "The current season's spring level relative to last year's spring captures a year-to-year intensity multiplier. Scaling the robust seasonal median by this ratio (capped to [0.5, 2.0]) adjusts for seasons that are stronger or weaker than last year. Expected benefit: if this year's flu is ~2x last year's (266 vs 137 in spring), the November forecast should reflect that, reducing systematic under- or over-prediction on long-lag origins.", "implementation_instructions": "Read history.csv and task.json. Parse dates, sort. Compute lag_days. If lag_days <= 28: prediction = last_val. If lag_days > 28: (1) Compute seasonal_date = target_end_date - 364d. Find rows within ±21d of seasonal_date; seasonal_median = their median (fallback: expand to ±35d, else last_val). (2) Compute ratio: take last 4 rows of history; for each, find the closest row to (that_date - 364d) within ±14d. Compute mean of last 4 values and mean of matched last-year values. ratio = mean_current / mean_lastyear. Cap ratio to [0.5, 2.0]. (3) prediction = capped_ratio * seasonal_median. Fallback: if no matched last-year rows or mean_lastyear <= 0, set ratio = 1.0 (use seasonal_median alone). Ensure finite and nonnegative; else 0.", "rationale": "In the long_lag fixed input, 2024-04-27 has 266 admissions while 2023-04-29 has only 137, a ~2x ratio. The parent ignores this signal entirely and uses the raw 652 from 2023-11-18. If the intensity shift persists into November, the true value is likely higher than 652, and a ratio-adjusted forecast would be closer.", "title": "YoY intensity ratio for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "Enters long-lag branch; last 4 weeks include 2024-04-27 (266); matched last-year includes 2023-04-29 (137); ratio > 1 (capped at 2.0); prediction = capped_ratio * seasonal_median, which exceeds 652."}}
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
Short-lag persistence with seasonal fallback for weekly Florida influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json. Parse dates, sort by date.
  2. Compute lag_days = (target_end_date - last_observed_date).days.
  3. If lag_days <= 28: the most recent observation is the best short-horizon predictor.
     Set prediction = last_val.
  4. If lag_days > 28: find the row closest to (target_end_date - 364 days).
     If the closest row is within 35 days, use its admissions value as the seasonal
     fallback. Otherwise fall back to last_val.
  5. Ensure the prediction is finite and nonnegative; otherwise set to 0.

Rationale:
  28 of 35 validation origins have a 14-day lag between the latest released observation
  and target_end_date. In this regime, the last observed value is the most direct
  available predictor and outperforms ratio-based methods that dilute the level signal.
  For the remaining origins with longer lags (up to 203 days), a previous-year same-date
  level provides a reasonable seasonal anchor.

Control trace (issue_date=2024-11-13, target_end_date=2024-11-23):
  - Last row: 2024-11-09, admissions=347
  - lag_days = (2024-11-23 - 2024-11-09).days = 14
  - 14 <= 28 → short-lag branch → prediction = 347.0  ✓
"""

import json
import os
import pandas as pd
import numpy as np


def main():
    # Read inputs
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open("./input/task.json") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # If no rows, write 0
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    last_date = df.iloc[-1]["date"]
    last_val = float(df.iloc[-1]["admissions"])

    # Compute lag in days
    lag_days = (target_end_date - last_date).days

    if lag_days <= 28:
        # Short-lag branch: persistence
        prediction = last_val
    else:
        # Long-lag branch: seasonal fallback
        seasonal_date = target_end_date - pd.Timedelta(days=364)
        date_diffs = (df["date"] - seasonal_date).abs()
        idx = date_diffs.idxmin()
        min_gap = date_diffs.min()

        if min_gap <= pd.Timedelta(days=35):
            prediction = float(df.loc[idx, "admissions"])
        else:
            prediction = last_val

    # Ensure finite and nonnegative
    prediction = float(prediction)
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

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
