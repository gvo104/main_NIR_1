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

sample_id: n088. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n043-d000", "hypothesis": "The parent's ±21-day window around the analogue date captures only one year's observations (since years are 365 days apart). Using the target's ISO week to pool observations from the same calendar position across all available years yields more data points, reducing variance for the 7 long-lag origins where seasonal analogues are the sole signal.", "implementation_instructions": "1. Read task.json and history.csv as before. 2. Compute gap_days; if ≤ 21, use persistence (unchanged). 3. For the long-lag branch: compute target_iso_week = target_end_date.isocalendar()[1]. 4. For each row in history, compute its ISO week number. 5. Select all rows where |row_iso_week - target_iso_week| ≤ 1 (i.e., same or adjacent ISO week). 6. If at least 2 rows are found from ≥ 2 different calendar years: forecast = mean of their admissions. 7. If fewer than 2 years are represented: fall back to the parent's ±21-day window approach. 8. If no observations match at all: fall back to median of all admissions. 9. Clip to nonnegative. Fallback for zero denominators: if no rows match the ISO week criterion, use the parent's ±21-day window; if that also yields nothing, use the median.", "rationale": "In the long_lag case, analogue_date = 2023-11-18. The parent's mask |date - 2023-11-18| ≤ 21 days only captures 2023 observations (2022-11-18 is 365 days away). The history spans 2022-10-01 to 2024-04-27, so 2022 data near ISO week 46 exists but is unused.", "title": "True multi-year ISO-week seasonal average", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27"], "expected": "The method selects observations from both 2022 and 2023 near ISO week 46 (the target's week), producing a multi-year mean. The forecast differs from the parent's single-year ±21-day average because it includes 2022 data that the parent's date-window excludes."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 357}, {"date": "2024-03-30", "admissions": 392}, {"date": "2024-04-06", "admissions": 411}, {"date": "2024-04-13", "admissions": 366}, {"date": "2024-04-20", "admissions": 217}, {"date": "2024-04-27", "admissions": 163}], "calendar_rows": [{"date": "2023-11-18", "admissions": 123}, {"date": "2023-04-29", "admissions": 37}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 354.33469387755105. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Multi-year seasonal average for long-lag NY influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv.
2. Compute gap_days = (target_end_date - last_observation_date).days.
3. If gap_days <= 21: use persistence (last observed admissions value).
4. Else (long-lag branch):
   a. Compute analogue_date = target_end_date - 364 days.
   b. Find all rows where |date - analogue_date| <= 21 days.
   c. If at least one is found: forecast = mean of their admissions values.
   d. If none within ±21 days: fall back to closest observation within ±28 days
      (parent behavior); if none within ±28 days, use median of all admissions.
5. Clip to nonnegative.

Deviation from parent: In the long-lag branch, instead of using a single
closest observation, we average all observations within ±21 days of the
seasonal analogue date. This provides a more robust seasonal estimate by
pooling multiple years' data around the same calendar position, reducing
year-specific noise for the 7 long-lag origins (161-203 day gaps).

No learned parameters; fully deterministic; runs in <1 second.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json") as f:
        task = json.load(f)

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # If history is empty, forecast = 0
    if len(history) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Compute gap in days between last observation and target end date
    last_date = history["date"].iloc[-1]
    gap_days = (target_end_date - last_date).days

    if gap_days <= 21:
        # Persistence: use last observed value as forecast
        forecast = float(history["admissions"].iloc[-1])
    else:
        # Seasonal analogue: find observations near (target_end_date - 364 days)
        analogue_date = target_end_date - pd.Timedelta(days=364)
        date_diffs = (history["date"] - analogue_date).abs()

        # Primary: mean of all observations within ±21 days
        mask_21 = date_diffs <= pd.Timedelta(days=21)
        if mask_21.any():
            forecast = float(history.loc[mask_21, "admissions"].mean())
        else:
            # Fallback: closest within ±28 days (parent behavior)
            mask_28 = date_diffs <= pd.Timedelta(days=28)
            if mask_28.any():
                idx_A = date_diffs.idxmin()
                forecast = float(history["admissions"].iloc[idx_A])
            else:
                # No close analogue available; fall back to median
                forecast = float(history["admissions"].median())

    # Clip to nonnegative
    forecast = max(0.0, float(forecast))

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
