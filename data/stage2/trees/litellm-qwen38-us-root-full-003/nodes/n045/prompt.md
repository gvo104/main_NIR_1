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

sample_id: n045. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n021-d001", "hypothesis": "The previous-year same-week provides a seasonal anchor that captures the typical magnitude at this point in the flu season. A weighted blend (0.6*persistence + 0.4*prev_year_same_week) reduces MAE on short-lag origins by incorporating seasonal context that pure persistence discards, especially when the current season tracks a similar trajectory to last year.", "implementation_instructions": "1. Read task.json and history.csv. Parse dates, sort by date. 2. Filter: keep rows with date <= issue_date and date < target_end_date. 3. If no rows remain, forecast = 0.0. 4. Compute gap_days = (target_end_date - last_date).days. 5. If gap_days > 28: use the parent's long-lag logic (prev-year same-week, fallback to y_last). 6. If gap_days <= 28 (short-lag): candidate = target_end_date - 364 days. Search for a row within 7 days of candidate in filtered history (same nearest-row logic as parent's long-lag branch). If found, let prev_year_val = that row's admissions. forecast = 0.6 * y_last + 0.4 * prev_year_val. 7. Fallback: if no row found within 7 days of candidate, forecast = y_last (pure persistence). 8. Clip to max(0, forecast). Replace non-finite with 0.0. 9. Write prediction.json.", "rationale": "In the short_lag fixed input, the previous year's same week (2023-11-25) had 4387 admissions while the current last observation (2024-11-09) is 2516. The parent's short-lag branch discards this seasonal reference entirely. The calendar_rows confirm 2023-11-25 is available in history.", "title": "Seasonal blend of persistence and previous-year same-week", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25"], "expected": "With y_last=2516 and prev_year_same_week=4387 (found at 2023-11-25), the blend gives 0.6*2516+0.4*4387=3264.4. Expected forecast is approximately 3264, strictly between 2516 and 4387."}}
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
Long-gap previous-year same-week analogue.

Mechanism:
  1. Read task.json and history.csv. Parse dates, sort by date.
  2. Filter: keep rows with date <= issue_date and date < target_end_date.
  3. If no rows remain, forecast = 0.0.
  4. Let last_date, y_last = latest row in filtered history.
  5. Compute gap_days = (target_end_date - last_date).days.
  6. If gap_days <= 28: forecast = y_last (short-lag: use most recent level).
  7. Else (long-lag): candidate = target_end_date - 364 days (preserves Saturday).
     - If candidate exists exactly in filtered history, use its admissions.
     - Otherwise, find nearest row within 7 days of candidate,
       preferring smaller |day_diff|, then earlier date on ties.
     - If no row found within 7 days, fallback to y_last.
  8. Clip to max(0, forecast), replace nonfinite with 0.0.
  9. Write prediction.json.

Applicability:
  When the latest released observation is more than 28 days before
  target_end_date, the current level is from a different season. The same
  Saturday 364 days earlier carries the target's seasonal state and is
  expected to reduce MAE on the 7 long-lag origins.

Control check:
  issue_date=2024-11-06, target_end_date=2024-11-16, last obs=2024-04-27 (2337).
  gap_days=203 > 28, candidate=2024-11-16-364d=2023-11-18, admissions=3422.
  Expected prediction: 3422.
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
