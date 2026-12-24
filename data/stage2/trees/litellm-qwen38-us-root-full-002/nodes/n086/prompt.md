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

sample_id: n086. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n042-d000", "hypothesis": "Averaging the target-week/last-week ratio across all available years reduces sensitivity to a single year's atypical seasonal shape (early or late peak), yielding a more stable short-lag forecast when the immediately preceding year's trajectory was unusual.", "implementation_instructions": "1. Read history.csv and task.json; sort by date. 2. Compute last_obs_date, last_val, target_end_date, and w as in the parent. 3. If w <= 4: determine last_week (ISO week of last_obs_date) and target_week (ISO week of target_end_date). 4. For each distinct calendar year present in history, compute the Saturday of last_week and the Saturday of target_week in that year. Use find_closest_value (within 7 days) to retrieve both values. 5. For each year where both values are found and the denominator > 0, compute ratio_y = target_val_y / last_val_y. 6. If at least one ratio exists: prediction = last_val * mean(all ratios). 7. Fallback: if no year yields a valid ratio, use persistence (prediction = last_val). 8. Clip to >= 0 and write JSON.", "rationale": "The parent uses only the previous year's ratio (e.g., 2023 week-47 / 2023 week-45). A single flu season can have an anomalous peak timing, making the ratio noisy. The 28 short-lag origins dominate the MAE, so robustifying this ratio has the largest leverage.", "title": "Multi-year seasonal ratio for short lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-11", "2023-11-25"], "expected": "prediction equals 2516 times the arithmetic mean of the week-47/week-45 ratio over all years in history where both weeks resolve; 2023 provides at least one valid ratio (week-47 value 3422 at 2023-11-18), so the persistence fallback is not triggered and the result is a positive finite number."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 5387.071282389412. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Seasonal ratio adjustment for short lag, latest-season analogue for long lag.

Mechanism:
- Read history.csv and task.json; sort by date.
- Let n = len(df), last_date = df['date'].iloc[-1], last_val = df['admissions'].iloc[-1].
- If n == 0: prediction = 0.
- If n == 1: prediction = last_val.
- Else compute w = (target_end_date - last_date).days / 7.0.
- If w <= 4 (short lag):
  1. Get ISO week number of last_obs_date and ISO week number of target_end_date.
  2. For the previous calendar year (last_obs_date.year - 1), compute the Saturday
     of each of those ISO weeks.
  3. Find the closest history row to each Saturday (within 7 days).
  4. If both found and denominator > 0: ratio = prev_year_target_week_val / prev_year_last_week_val
     prediction = last_val * ratio
  5. Fallback: if either previous-year value not found or denominator is zero, use persistence.
- If w > 4 (long lag): latest-season analogue (most recent year with matching ISO week).
- Clip to >= 0. Write finite JSON to ./working/prediction.json.

Deviation from parent:
- Short lag branch now uses seasonal ratio from the previous year instead of pure persistence.
  This exploits the seasonal shape (e.g., week 47 is typically ~1.58x week 45 during flu
  onset) to improve forecasts during seasonal transitions where the target week is at a
  different intensity than the last observed week.
"""

import json
import os
from datetime import datetime, timedelta
import numpy as np
import pandas as pd


def saturday_of_iso_week(year, week):
    """Return the Saturday (as datetime) of the given ISO week in the given calendar year."""
    jan4 = datetime(year, 1, 4)
    monday_w1 = jan4 - timedelta(days=jan4.weekday())
    monday_target = monday_w1 + timedelta(weeks=week - 1)
    saturday = monday_target + timedelta(days=5)
    return saturday


def find_closest_value(df, target_ts, max_days=7):
    """Find the admissions value closest to target_ts within max_days. Return None if not found."""
    diffs = (df["date"] - target_ts).abs()
    min_diff = diffs.min()
    if min_diff <= pd.Timedelta(days=max_days):
        idx = diffs.idxmin()
        return float(df["admissions"].iloc[idx])
    return None


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    elif n == 1:
        prediction = float(df["admissions"].iloc[0])
    else:
        last_obs_date = df["date"].iloc[-1]
        last_val = float(df["admissions"].iloc[-1])
        w = (target_end_date - last_obs_date).days / 7.0

        if w <= 4:
            # Short lag: seasonal ratio adjustment from previous year
            last_iso = last_obs_date.isocalendar()
            last_week = last_iso[1]  # ISO week number of last observed date

            target_iso = target_end_date.isocalendar()
            target_week = target_iso[1]  # ISO week number of target

            prev_year = int(last_obs_date.year) - 1

            # Compute the Saturday of each ISO week in the previous year
            sat_last_week = saturday_of_iso_week(prev_year, last_week)
            sat_target_week = saturday_of_iso_week(prev_year, target_week)

            prev_last_val = find_closest_value(df, pd.Timestamp(sat_last_week))
            prev_target_val = find_closest_value(df, pd.Timestamp(sat_target_week))

            if (
                prev_last_val is not None
                and prev_target_val is not None
                and prev_last_val > 0
            ):
                ratio = prev_target_val / prev_last_val
                prediction = last_val * ratio
            else:
                # Fallback: persistence when previous-year data unavailable
                prediction = last_val
        else:
            # Long lag: latest-season analogue
            target_iso = target_end_date.isocalendar()
            target_week = target_iso[1]  # ISO week number

            years = sorted(df["date"].dt.year.unique(), reverse=True)

            prediction = None
            for year in years:
                candidate = saturday_of_iso_week(int(year), target_week)
                candidate_ts = pd.Timestamp(candidate)

                diffs = (df["date"] - candidate_ts).abs()
                min_diff = diffs.min()

                if min_diff <= pd.Timedelta(days=7):
                    idx = diffs.idxmin()
                    prediction = float(df["admissions"].iloc[idx])
                    break

            if prediction is None:
                # Fallback: median of admissions in the same calendar month
                target_month = target_end_date.month
                same_month = df[df["date"].dt.month == target_month]
                if len(same_month) > 0:
                    prediction = float(same_month["admissions"].median())
                else:
                    prediction = float(df["admissions"].median())

        prediction = max(0.0, prediction)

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
