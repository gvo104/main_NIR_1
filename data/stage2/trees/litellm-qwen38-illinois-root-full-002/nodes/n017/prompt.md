# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Illinois influenza hospital admissions.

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
- 2022-10-01,10
- 2022-10-08,12
- 2022-10-15,28
- 2024-04-13,186
- 2024-04-20,122
- 2024-04-27,86

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n017. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n007-d001", "hypothesis": "For the 7 long-lag origins (161-203 days), the current flu season is complete in the history. Comparing the current season's peak to last year's peak yields a severity ratio that calibrates the annual analogue, using the full current-season trajectory the parent discards. This should improve forecasts when the current season is notably stronger or weaker than the previous year.", "implementation_instructions": "Read task.json and history.csv. Compute target_lag_days. For target_lag_days > 30: (1) Define current season as rows with date >= (last_date's year - 1)-10-01 and date <= last_date. Compute current_peak = max(admissions) in that window. (2) Define last-year season as the same 7-month window shifted back 365 days. Compute last_year_peak = max(admissions) in that window. (3) If last_year_peak > 5: calibration = current_peak / last_year_peak. Else: calibration = 1.0. (4) analogue_at_target = closest row to (target_end_date - 365d). (5) prediction = analogue_at_target * calibration. Clamp to max(0, prediction). For target_lag_days <= 30: keep parent logic unchanged. Fallback: if either season window has no rows, set calibration = 1.0.", "rationale": "The parent uses only a single point from last year (analogue_at_target) for long-lag origins, ignoring 83+ rows of current-season data that reveal the season's relative severity. The long_lag case shows a current-season peak of 216 (2024-03-23) versus last year's data available in the 83-row history, providing a calibration signal.", "title": "Season-Severity-Calibrated Analogue for Long Lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "Code enters long-lag branch (lag=203>30), computes current_season_peak from rows in Oct 2023-Apr 2024 (peak>=216 from 2024-03-23), computes last_year_peak from Oct 2022-Apr 2023 rows, and outputs analogue_at_target(72) * calibration_factor, which is finite and nonnegative"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 216}, {"date": "2024-03-30", "admissions": 204}, {"date": "2024-04-06", "admissions": 182}, {"date": "2024-04-13", "admissions": 186}, {"date": "2024-04-20", "admissions": 122}, {"date": "2024-04-27", "admissions": 86}], "calendar_rows": [{"date": "2023-11-18", "admissions": 72}, {"date": "2023-04-29", "admissions": 19}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 283.61159249969654. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal Ratio Scaling for weekly Illinois influenza hospital admissions.

Mechanism:
- For target_lag_days <= 30 (short lag):
  - Find analogue_at_target: admissions of the row closest to (target_end_date - 365 days)
  - Find analogue_at_last: admissions of the row closest to (last_date - 365 days)
  - If analogue_at_last > 5: prediction = last_obs * (analogue_at_target / analogue_at_last)
  - Else (small/zero denominator fallback): prediction = analogue_at_target
- For target_lag_days > 30 (long lag):
  - prediction = analogue_at_target (annual analogue directly, since the ratio
    would be unreliable over a multi-month gap)
- Clamp to max(0, prediction).

Rationale: The ratio captures both the current season's level (via last_obs) and
the expected seasonal change over the forecast window (via the year-over-year shape).
For short-lag origins, this reflects typical week-over-week growth/decline in that
part of the flu season, anchoring the forecast to the actual current level rather
than an absolute last-year value. This is expected to improve over the parent's
linear trend extrapolation, which can be noisy on 8 weeks of mixed-season data.

Check trace (n007):
  target_end_date=2024-11-23, last_date=2024-11-09, last_obs=34, lag=14 days
  analogue_target_date = 2023-11-23 -> closest row 2023-11-25 -> 102
  analogue_last_date   = 2023-11-09 -> closest row 2023-11-11 -> 54
  54 > 5, so prediction = 34 * (102/54) = 64.22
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
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    last_date = df["date"].iloc[-1]
    last_obs = float(df["admissions"].iloc[-1])

    target_lag_days = (target_end_date - last_date).days

    def find_analogue(target_date):
        """Return the admission value of the observation closest to target_date."""
        date_diffs = (df["date"] - target_date).abs()
        idx = date_diffs.idxmin()
        return float(df["admissions"].iloc[idx])

    if target_lag_days <= 30:
        # Short lag: seasonal ratio scaling
        analogue_target_date = target_end_date - pd.Timedelta(days=365)
        analogue_last_date = last_date - pd.Timedelta(days=365)

        analogue_at_target = find_analogue(analogue_target_date)
        analogue_at_last = find_analogue(analogue_last_date)

        if analogue_at_last > 5:
            prediction = last_obs * (analogue_at_target / analogue_at_last)
        else:
            # Zero/small denominator fallback
            prediction = analogue_at_target
    else:
        # Long lag (> 30 days): use annual analogue directly
        analogue_target_date = target_end_date - pd.Timedelta(days=365)
        prediction = find_analogue(analogue_target_date)

    # Ensure finite and nonnegative
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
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
