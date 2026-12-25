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

sample_id: n091. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n044-d001", "hypothesis": "Averaging the same calendar week across all available years reduces sensitivity to a single atypical season, providing a more robust estimate for the 7 long-lag origins where no recent trend information is available and the last observation is 161-203 days before the target.", "implementation_instructions": "1. Read task.json and history.csv. Parse dates, sort by date.\n2. Filter: keep rows with date <= issue_date and date < target_end_date.\n3. If no rows remain, forecast = 0.0.\n4. Compute gap_days = (target_end_date - last_date).days.\n5. If gap_days <= 28: use parent's short-lag logic (linear trend on last min(6,len) observations, fallback y_last).\n6. If gap_days > 28 (long-lag):\n   a. collected = empty list.\n   b. For k = 1, 2, 3, 4: anchor = target_end_date - 364*k days. Find all rows in df within ±7 days of anchor. Append their admissions values to collected.\n   c. If collected is non-empty: forecast = mean(collected).\n   d. Fallback: if collected is empty (no rows found for any k), use y_last.\n7. Clip to max(0, forecast). Replace non-finite with 0.0.\n8. Write prediction.json.", "rationale": "The long_lag case targets 2024-11-16 with last observation at 2024-04-27 (2337). The parent uses only the 2023-11-18 value (3422). The history spans from 2022-10-01, so 2022-11-19 should also be available, enabling a 2-year average that smooths year-to-year variation in peak timing and magnitude.", "title": "Multi-year seasonal average for long-lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "Method enters long-lag branch (gap=203>28); for k=1 finds 2023-11-18 (3422) within ±7 days; for k=2 searches near 2022-11-19 (history starts 2022-10-01 so it should exist); forecast is the mean of all found values, finite and positive, differing from the parent's single-year value of 3422."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6149.21088435374. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Linear trend extrapolation for short-lag, previous-year same-week for long-lag.

Mechanism:
  1. Read task.json and history.csv. Parse dates, sort by date.
  2. Filter: keep rows with date <= issue_date and date < target_end_date.
  3. If no rows remain, forecast = 0.0.
  4. Compute gap_days = (target_end_date - last_date).days.
  5. If gap_days > 28: use the parent's long-lag logic (prev-year same-week, fallback to y_last).
  6. If gap_days <= 28 (short-lag): take the last N = min(6, len(df)) observations.
     Let x = day offset from first of these N points (0, 7, 14, ...).
     Let y = admissions. Fit a degree-1 polynomial (np.polyfit).
     Extrapolate to x_target = (target_end_date - first_of_N).days.
     forecast = predicted value at x_target.
  7. Fallback: if N < 3, or polyfit produces non-finite result, or predicted value < 0,
     use y_last (persistence).
  8. Clip to max(0, forecast). Replace non-finite with 0.0.
  9. Write prediction.json.

Applicability:
  When the flu season is in a clear rising or falling phase, the target value
  14 days ahead differs from the last observation by the trend increment.
  A linear fit to the last 4-6 observations captures this direction and magnitude,
  reducing MAE on the 28 short-lag origins where the parent uses pure persistence.

Control check:
  issue_date=2024-11-13, target_end_date=2024-11-23, last obs=2024-11-09 (2516).
  gap_days=14 <= 28, N=6, x=[0,7,14,21,28,35], y=[287,261,548,1070,1440,2516].
  x_target=49. Linear extrapolation gives ~2975 > 2516 (persistence), as expected.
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

        if gap_days <= 28:
            # Short-lag: linear trend extrapolation
            N = min(6, len(df))
            if N < 3:
                forecast = y_last
            else:
                recent = df.iloc[-N:]
                first_of_N = recent["date"].iloc[0]
                x = (recent["date"] - first_of_N).dt.days.astype(float).values
                y = recent["admissions"].astype(float).values
                x_target = (target_end_date - first_of_N).days

                try:
                    coeffs = np.polyfit(x, y, 1)
                    predicted = np.polyval(coeffs, x_target)
                    if not np.isfinite(predicted) or predicted < 0:
                        forecast = y_last
                    else:
                        forecast = float(predicted)
                except Exception:
                    forecast = y_last
        else:
            # Long-gap branch: use previous year same-week
            candidate = target_end_date - pd.Timedelta(days=364)

            # Check if candidate is exactly in the history
            mask_exact = df["date"] == candidate
            if mask_exact.any():
                forecast = float(df.loc[mask_exact, "admissions"].iloc[0])
            else:
                # Search for nearest row within 7 days of candidate
                day_diffs = (df["date"] - candidate).dt.days
                within_7 = day_diffs.abs() <= 7
                if within_7.any():
                    candidates = df[within_7].copy()
                    candidates["abs_diff"] = (
                        candidates["date"] - candidate
                    ).dt.days.abs()
                    # Sort by abs_diff ascending, then by date ascending (earlier preferred)
                    candidates = candidates.sort_values(
                        ["abs_diff", "date"], ascending=[True, True]
                    )
                    forecast = float(candidates["admissions"].iloc[0])
                else:
                    # Fallback to y_last
                    forecast = y_last

    # Ensure finite and nonnegative
    forecast = max(0.0, float(forecast))
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write prediction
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
