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

sample_id: n089. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n043-d001", "hypothesis": "When the current season's peak intensity differs from last year's peak, the raw 364-day-prior seasonal analog is biased. Scaling the analog by a damped peak ratio (1 + 0.3*(ratio-1)) corrects for inter-season intensity differences, reducing MAE on the 7 long-lag origins.", "implementation_instructions": "1. Read task.json and history.csv. Parse dates, sort by date. Filter: date <= issue_date and date < target_end_date. If no rows, write 0.0.\n2. Let last_date = max date, y_last = its admissions. Compute gap_days = (target_end_date - last_date).days.\n3. If gap_days <= 21: forecast = y_last (persistence, same as parent).\n4. If gap_days > 21 (long-lag):\n   a. Compute seasonal analog: anchor = target_end_date - 364 days. Find row closest to anchor within +/-7 days. If found, analog = that row's admissions. If not found, forecast = y_last and skip to step 5.\n   b. Compute current_season_peak: max admissions in the last min(30, len(df)) rows of filtered history.\n   c. Compute last_year_window: rows with date in [target_end_date - 728 days, target_end_date - 364 days]. If any rows exist, last_year_peak = max admissions in that window. If no rows, last_year_peak = None.\n   d. If last_year_peak is not None and last_year_peak > 0 and current_season_peak > 0:\n      - ratio = current_season_peak / last_year_peak\n      - If 0.3 <= ratio <= 5.0: scale = 1.0 + 0.3 * (ratio - 1.0); forecast = analog * scale\n      - Else: forecast = analog\n   e. If last_year_peak is None or <= 0 or current_season_peak <= 0: forecast = analog (no scaling, fallback to raw analog).\n5. Clip to max(0, forecast), replace nonfinite with 0.0. Write prediction.json.", "rationale": "In the long_lag fixed input, the current season's peak is 5911 (2024-03-23) while the seasonal analog at 2023-11-18 is 3422. The 2023-24 season is clearly more intense than 2022-23 (calendar_rows show 2023-04-29 = 909 vs the 2023-24 season's values in the thousands). The raw analog of 3422 likely underestimates the November 2024 level if the current season maintains its relative intensity.", "title": "Peak-ratio scaled seasonal analog for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-03-23", "2024-04-27", "2023-11-18"], "expected": "Scaling branch triggers: analog = 3422 (2023-11-18), current_season_peak >= 5911 (2024-03-23), last_year_peak from 2022-23 season window. Since 2023-24 peak (5911) exceeds 2022-23 peak, ratio > 1, so forecast = 3422 * (1 + 0.3*(ratio-1)) > 3422"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6235.571428571428. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal analog for long-lag origins with persistence for short-lag.

Mechanism:
  1. Read task.json and history.csv. Parse dates, sort by date.
  2. Filter: keep only rows with date <= issue_date and date < target_end_date.
  3. If no rows remain, write prediction 0.0.
  4. Let last_date = max date, y_last = its admissions.
  5. Compute gap_days = (target_end_date - last_date).days.
  6. If gap_days <= 21: forecast = y_last (persistence).
  7. If gap_days > 21: compute anchor = target_end_date - 364 days.
     Find the row in the filtered history whose date is closest to anchor
     (within +/- 7 days to ensure same week alignment). If found, forecast =
     that row's admissions. If no row within +/- 7 days of anchor exists,
     fall back to forecast = y_last.
  8. Clip to max(0, forecast), replace nonfinite with 0.0.
  9. Write prediction.json.

Applicability:
  For long-lag origins where the last observation is more than 3 weeks before
  the target week, the previous year's value at the same calendar week (364
  days prior, preserving Saturday alignment) is a better predictor than the
  last stale spring observation because it directly captures the seasonal
  level at the target time.

Deviation from parent:
  The parent used a 12-week EW average for long-lag origins, which averages
  declining spring values and discards the direct seasonal reference. This
  implementation replaces that with the exact seasonal analog (364 days prior),
  which is a stronger signal for the target week's level.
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
            # Seasonal analog: target_end_date minus 364 days (exactly 52 weeks)
            anchor = target_end_date - pd.Timedelta(days=364)
            # Find the row closest to anchor within +/- 7 days
            date_diffs = (df["date"] - anchor).abs()
            mask = date_diffs <= pd.Timedelta(days=7)

            if mask.any():
                closest_idx = date_diffs[mask].idxmin()
                forecast = float(df.loc[closest_idx, "admissions"])
            else:
                # Fallback to persistence if no seasonal analog available
                forecast = y_last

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
