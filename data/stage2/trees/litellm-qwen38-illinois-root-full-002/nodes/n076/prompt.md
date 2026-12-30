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

sample_id: n076. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n037-d000", "hypothesis": "For 14-day lag origins the seasonal ratio adds noise around last_obs; pure persistence is more accurate. For long-lag origins, peak-to-peak season calibration provides a stable severity ratio that outperforms the mean-based approach. Combining the best mechanism per regime should reduce overall MAE below both n000 (275.23) and n017 (281.26).", "implementation_instructions": "Read task.json and history.csv as in parent. Compute target_lag_days = (target_end_date - last_date).days. If target_lag_days <= 30: prediction = last_obs (persistence, no seasonal ratio). If target_lag_days > 30: (1) Define current_season window [Oct 1 of (last_date.year-1), last_date] and last_year_season window shifted back 365 days. (2) Find current_peak = max admissions in current_season_rows; last_peak = max admissions in last_year_season_rows. (3) If last_peak > 5: calibration = current_peak / last_peak; else calibration = 1.0. (4) If either window has zero rows: calibration = 1.0. (5) analogue_at_target = admissions of row closest to (target_end_date - 365d). (6) prediction = analogue_at_target * calibration. Clamp to max(0, prediction); if not finite set to 0.0. Write to ./working/prediction.json.", "rationale": "n000 (persistence) scored 275.23, 8 points better than the parent (283.10). n017 (peak-calibrated long-lag) scored 281.26, 1.84 points better than the parent's mean-calibrated long-lag. The short-lag seasonal ratio is a small adjustment that on net hurts accuracy; the peak ratio is more robust than the mean for 7 long-lag origins.", "title": "Persistence Short-Lag with Peak-Calibrated Long-Lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-02", "2024-11-09"], "expected": "target_lag_days = 14 <= 30, so prediction = last_obs = 34.0 (persistence branch)"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 283.10214675418524. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Mean-Based Season Calibration for Long Lag.

Mechanism:
- For target_lag_days <= 30 (short lag): same as parent (seasonal ratio scaling)
  - analogue_at_target = admissions closest to (target_end_date - 365d)
  - analogue_at_last = admissions closest to (last_date - 365d)
  - If analogue_at_last > 5: prediction = last_obs * (analogue_at_target / analogue_at_last)
  - Else: prediction = analogue_at_target

- For target_lag_days > 30 (long lag):
  1. Current season window: [Oct 1 of (last_date.year - 1), last_date]
  2. Last-year season window: same window shifted back 365 days
  3. mean_current = mean(admissions) in current season window
  4. mean_last = mean(admissions) in last-year season window
  5. calibration = mean_current / mean_last (if mean_last > 5, else 1.0)
  6. analogue_at_target = admissions of row closest to (target_end_date - 365d)
  7. prediction = analogue_at_target * calibration
  Fallback: if either season window has no rows, calibration = 1.0

- Clamp to max(0, prediction); if not finite, set to 0.0.

Rationale: The parent's long-lag mechanism uses current_peak/last_year_peak as a single
scalar. A mean-based ratio smooths over weekly noise and is less affected by one outlier
week, giving a more representative severity comparison between seasons.

Check trace (n037):
  target_end_date=2024-11-16, last_date=2024-04-27, lag=203 days > 30
  Current season: 2023-10-01 to 2024-04-27
  Last-year season: 2022-10-01 to 2023-04-27
  analogue_at_target: closest to 2023-11-16 -> 2023-11-18 -> 72
  prediction = 72 * (mean_current / mean_lastyear)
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
        # Long lag (> 30 days): mean-based season calibration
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

        # Compute calibration factor from mean-of-season ratio
        if len(current_season_rows) > 0 and len(last_year_rows) > 0:
            mean_current = float(current_season_rows["admissions"].mean())
            mean_last = float(last_year_rows["admissions"].mean())
            if mean_last > 5:
                calibration = mean_current / mean_last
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
