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

sample_id: n088. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n043-d000", "hypothesis": "When the epidemic is in a clear growth or decline phase (last value differs by >50% from value 3 weeks prior), the next week continues in that direction. Adding a damped momentum term (half the average weekly change) to pure persistence reduces MAE on the 28 short-lag origins where the parent currently uses unadjusted persistence.", "implementation_instructions": "1. Read task.json and history.csv. Parse dates, sort by date. Filter: date <= issue_date and date < target_end_date. If no rows, write 0.0.\n2. Let last_date = max date, y_last = its admissions. Compute gap_days = (target_end_date - last_date).days.\n3. If gap_days > 21: use the parent's seasonal analog logic unchanged (anchor = target_end_date - 364 days, find closest row within +/-7 days, fallback to y_last).\n4. If gap_days <= 21 (short-lag):\n   a. Let ref_date = last_date - 21 days. Find the row in filtered history whose date is closest to ref_date (within +/-7 days). Call its admissions y_ref.\n   b. If no such row exists (e.g., history too short), forecast = y_last.\n   c. Otherwise compute ratio = y_last / y_ref (guard: if y_ref == 0, use y_ref = 1 to avoid division by zero; if y_ref is still 0 after guard, forecast = y_last).\n   d. If ratio > 1.5: avg_weekly_change = (y_last - y_ref) / 3.0; forecast = y_last + 0.5 * avg_weekly_change.\n   e. If ratio < 0.67: avg_weekly_change = (y_last - y_ref) / 3.0; forecast = y_last + 0.5 * avg_weekly_change.\n   f. Otherwise: forecast = y_last (pure persistence).\n5. Clip to max(0, forecast), replace nonfinite with 0.0. Write prediction.json.", "rationale": "In the short_lag fixed input, recent values are 287, 261, 548, 1070, 1440, 2516 — a strong upward trend where the last value (2516) is 2.35x the value 3 weeks prior (1070). Pure persistence ignores this momentum, likely underestimating the target week during growth phases that dominate the 28 short-lag origins.", "title": "Momentum-adjusted persistence for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-26", "2024-11-02", "2024-11-09"], "expected": "Momentum branch triggers: y_last=2516, y_ref (closest to 2024-10-19) = 548, ratio = 2516/548 = 4.59 > 1.5, so forecast = 2516 + 0.5*(2516-548)/3 = 2516 + 328 = 2844 > 2516"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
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
