# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly US influenza hospital admissions.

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
- 2022-10-01,891
- 2022-10-08,1276
- 2022-10-15,1618
- 2024-04-13,3957
- 2024-04-20,2860
- 2024-04-27,2337

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n043. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n020-d001", "hypothesis": "For long-lag origins (gap > 21 days), the previous year's admissions at the same calendar week is a better predictor than the last spring observation because it directly captures the seasonal level at the target time. This should reduce MAE on the 7 long-lag origins by using the correct seasonal reference rather than a decaying spring level.", "implementation_instructions": "1. Read task.json and history.csv. Parse dates, sort by date.\n2. Filter: keep only rows with date <= issue_date and date < target_end_date.\n3. If no rows remain, write prediction 0.0.\n4. Let last_date = max date, y_last = its admissions.\n5. Compute gap_days = (target_end_date - last_date).days.\n6. If gap_days <= 21: forecast = y_last (persistence, same as parent).\n7. If gap_days > 21: compute anchor = target_end_date - 364 days. Find the row in the filtered history whose date is closest to anchor (within +/- 7 days to ensure same week alignment). If found, forecast = that row's admissions. If no row within +/- 7 days of anchor exists, fall back to forecast = y_last.\n8. Clip to max(0, forecast), replace nonfinite with 0.0.\n9. Write prediction.json.\n\nRequired inputs: ./input/task.json (issue_date, target_end_date), ./input/history.csv (date, admissions).\nFallback: if no historical row is within 7 days of the seasonal anchor, use y_last (persistence). If history is empty, predict 0.0.", "rationale": "The long_lag fixed input shows calendar_row 2023-11-18 = 3422, which is the exact seasonal analog for target week 2024-11-16 (364 days prior). The parent's EW average of declining spring values (2337-5911) discards this direct seasonal reference, and n000's pure persistence (2337) also ignores it.", "title": "Seasonal analog for long-lag origins", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "forecast equals 3422.0 (the value at 2023-11-18, which is exactly target_end_date 2024-11-16 minus 364 days and present in the calendar_rows)"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6916.392152677833. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Short-lag persistence with EW fallback.

Mechanism:
  1. Read task.json and history.csv. Parse dates, sort by date.
  2. Filter: keep only rows with date <= issue_date and date < target_end_date.
  3. If no rows remain, write prediction 0.0.
  4. Let last_date = max date, y_last = its admissions.
  5. Compute gap_days = (target_end_date - last_date).days.
  6. If gap_days <= 21: forecast = y_last (persistence).
  7. Otherwise: EW average of last min(12, n) rows with half_life=4.0.
  8. Clip to max(0, forecast), replace nonfinite with 0.0.
  9. Write prediction.json.

Applicability:
  When the latest released observation is within 3 weeks of target_end_date,
  the last value is the strongest one-week signal (persistence). For longer
  gaps, the EW average provides a more robust level estimate.

Deviation from parent:
  The parent always used the 12-week EW average regardless of the gap between
  the last observation and target_end_date. This implementation switches to
  pure persistence when gap_days <= 21, which is the dominant case in the
  validation set (28 of 35 origins have target_lag_days=14).
"""

import json
import os

import numpy as np
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter: date <= issue_date and date < target_end_date
    df = df[(df["date"] <= issue_date) & (df["date"] < target_end_date)].reset_index(
        drop=True
    )

    if len(df) == 0:
        forecast = 0.0
    else:
        last_date = df["date"].iloc[-1]
        y_last = float(df["admissions"].iloc[-1])
        gap_days = (target_end_date - last_date).days

        if gap_days <= 21:
            forecast = y_last
        else:
            n = min(12, len(df))
            recent = df.tail(n).reset_index(drop=True)
            # i=0 for most recent (last row), i increases going backward
            i = np.arange(n - 1, -1, -1)  # [n-1, n-2, ..., 1, 0]
            half_life = 4.0
            weights = 0.5 ** (i / half_life)
            values = recent["admissions"].values.astype(float)
            forecast = float(np.sum(weights * values) / np.sum(weights))

    # Ensure finite and nonnegative
    forecast = max(0.0, forecast)
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write prediction
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(forecast)}, f)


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
