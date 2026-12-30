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

sample_id: n037. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n017-d001", "hypothesis": "Peak-to-peak calibration is sensitive to a single extreme week in either season window. Replacing the peak ratio with the mean-of-season ratio provides a more stable calibration factor, reducing error on the 7 long-lag origins where a single anomalous peak week could distort the scaling by 20-40%.", "implementation_instructions": "For target_lag_days > 30: (1) Define current_season window: [Oct 1 of (last_date.year - 1), last_date]. (2) Define last_year_season window: same window shifted back 365 days. (3) Filter history rows into each window. (4) If both windows have >= 1 row: mean_current = mean(admissions in current window); mean_last = mean(admissions in last-year window); if mean_last > 5: calibration = mean_current / mean_last; else calibration = 1.0. (5) If either window is empty: calibration = 1.0. (6) analogue_at_target = admissions closest to (target_end_date - 365d). (7) prediction = analogue_at_target * calibration. For target_lag_days <= 30: keep the parent's short-lag logic unchanged. Clamp to max(0, prediction); if not finite, set to 0.0. Required inputs: history.csv, task.json.", "rationale": "The parent's long-lag mechanism uses current_peak/last_year_peak as a single scalar. In the long_lag fixed input, the current season includes values up to 216 (2024-03-23) while the last-year season's peak is unknown but likely lower. A mean-based ratio smooths over weekly noise and is less affected by one outlier week, giving a more representative severity comparison.", "title": "Mean-Based Season Calibration for Long Lag", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "last_date=2024-04-27, current season window 2023-10-01 to 2024-04-27, last-year window 2022-10-01 to 2023-04-27. analogue_at_target=72 (2023-11-18). Prediction = 72 * (mean_current / mean_lastyear), which differs from parent's 72 * (peak_current / peak_lastyear) and should be closer to 72 since means are less extreme than peaks."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 216}, {"date": "2024-03-30", "admissions": 204}, {"date": "2024-04-06", "admissions": 182}, {"date": "2024-04-13", "admissions": 186}, {"date": "2024-04-20", "admissions": 122}, {"date": "2024-04-27", "admissions": 86}], "calendar_rows": [{"date": "2023-11-18", "admissions": 72}, {"date": "2023-04-29", "admissions": 19}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 281.2573416894248. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Season-Severity-Calibrated Analogue for Long Lag.

Mechanism:
- For target_lag_days <= 30 (short lag): same as parent (seasonal ratio scaling)
  - analogue_at_target = admissions closest to (target_end_date - 365d)
  - analogue_at_last = admissions closest to (last_date - 365d)
  - If analogue_at_last > 5: prediction = last_obs * (analogue_at_target / analogue_at_last)
  - Else: prediction = analogue_at_target

- For target_lag_days > 30 (long lag):
  1. Current season window: [(last_date.year - 1)-10-01, last_date]
  2. Last-year season window: same window shifted back 365 days
  3. current_peak = max(admissions) in current season window
  4. last_year_peak = max(admissions) in last-year season window
  5. calibration = current_peak / last_year_peak (if last_year_peak > 5, else 1.0)
  6. analogue_at_target = admissions of row closest to (target_end_date - 365d)
  7. prediction = analogue_at_target * calibration
  Fallback: if either season window has no rows, calibration = 1.0

- Clamp to max(0, prediction); if not finite, set to 0.0.

Rationale: For long-lag origins the current flu season is already complete in the
history. Comparing the current season's peak to last year's peak yields a severity
ratio that calibrates the annual analogue, leveraging the full current-season
trajectory rather than relying solely on a single last-year point.

Check trace (n007-d001):
  target_end_date=2024-11-16, last_date=2024-04-27, lag=203 days > 30
  Current season: 2023-10-01 to 2024-04-27, peak >= 216 (from 2024-03-23)
  Last-year season: 2022-10-01 to 2023-04-27
  analogue_at_target: closest to 2023-11-16 -> 2023-11-18 -> 72
  prediction = 72 * (current_peak / last_year_peak), finite and nonnegative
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
        # Short lag: seasonal ratio scaling (parent logic unchanged)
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
        # Long lag (> 30 days): season-severity-calibrated analogue
        # Define current season window: Oct 1 of (last_date.year - 1) through last_date
        current_season_start = pd.Timestamp(year=last_date.year - 1, month=10, day=1)
        current_season_end = last_date

        # Define last-year season window: same window shifted back 365 days
        last_year_season_start = current_season_start - pd.Timedelta(days=365)
        last_year_season_end = current_season_end - pd.Timedelta(days=365)

        # Filter rows in each window
        current_season_mask = (df["date"] >= current_season_start) & (
            df["date"] <= current_season_end
        )
        last_year_mask = (df["date"] >= last_year_season_start) & (
            df["date"] <= last_year_season_end
        )

        current_season_rows = df[current_season_mask]
        last_year_rows = df[last_year_mask]

        # Compute calibration factor from peak-to-peak ratio
        if len(current_season_rows) > 0 and len(last_year_rows) > 0:
            current_peak = float(current_season_rows["admissions"].max())
            last_year_peak = float(last_year_rows["admissions"].max())
            if last_year_peak > 5:
                calibration = current_peak / last_year_peak
            else:
                calibration = 1.0
        else:
            # Fallback: either season window has no rows
            calibration = 1.0

        # Annual analogue at target date
        analogue_target_date = target_end_date - pd.Timedelta(days=365)
        analogue_at_target = find_analogue(analogue_target_date)

        prediction = analogue_at_target * calibration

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
