# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Florida influenza hospital admissions.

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
- 2022-10-01,78
- 2022-10-08,113
- 2022-10-15,101
- 2024-04-13,328
- 2024-04-20,243
- 2024-04-27,266

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n046. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n022-d000", "hypothesis": "When the target is in peak flu season (Oct-Mar) but the last observation is in the off-season (Apr-Sep), the recent level is a poor predictor of peak values. Increasing the analogue weight from 0.4 to 0.7 in this phase-mismatch scenario should reduce systematic under-prediction on the 7 long-lag origins, lowering overall MAE by roughly 5-15 points.", "implementation_instructions": "Read history.csv and task.json as in parent. Compute target_lag_days. If target_lag_days > 14 (long-lag branch): (1) Determine target month from target_end_date. If month in {10,11,12,1,2,3} mark target_phase='peak', else 'off'. (2) Determine last_obs month from last observation date. If month in {4,5,6,7,8,9} mark obs_phase='off', else 'peak'. (3) If target_phase=='peak' and obs_phase=='off': weight_recent=0.3, weight_analogue=0.7. Otherwise keep weight_recent=0.6, weight_analogue=0.4. (4) Compute analogue as closest observation to target_end_date - 364 days (same as parent). (5) prediction = weight_recent * last_obs_value + weight_analogue * analogue_value. Fallback: if n_rows < 53 or analogue more than 21 days off, use persistence (last_obs_value). Safety: if prediction not finite or negative, use median of all observations. Short-lag branch unchanged from parent.", "rationale": "The long_lag fixed input shows last_obs on 2024-04-27 (266, off-season) targeting 2024-11-16 (peak season). The parent's 0.6*266+0.4*652=420.4 is pulled down by the spring value. The annual analogue (652) is far more representative of a November target. The n010→n022 improvement (404.93→364.00) came entirely from short-lag changes, leaving long-lag suboptimal.", "title": "Seasonal-phase-aware long-lag blend", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-11-18", "2023-04-29"], "expected": "Target 2024-11-16 is peak (Nov), last obs 2024-04-27 is off-season (Apr), so branch uses 0.3*266+0.7*652=536.2, which is greater than parent's 420.4"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 364.0039173738045. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal-ratio adjusted forecast for short-lag origins in weekly Florida influenza hospital admissions.

Mechanism:
- Short-lag (target_lag_days <= 14): Apply a seasonal ratio to capture week-over-week
  seasonal acceleration. Find the observation closest to (last_obs_date - 364 days)
  as last_year_recent, and the observation closest to (target_end_date - 364 days)
  as last_year_target. If both are within 21 days of their anchors and last_year_recent > 0,
  compute ratio = last_obs_value / last_year_recent and prediction = ratio * last_year_target.
  This captures the expected seasonal increase between the last observed week and the
  target week, as seen in the same period last year.

- Long-lag (target_lag_days > 14): Convex blend of the recent level (last observation)
  and the annual analogue (closest observation to target_end_date - 364 days),
  with weights 0.6 (recent) and 0.4 (analogue).

Fallbacks:
- Short-lag: if either anchor is more than 21 days off, or ratio > 5 or ratio < 0.2,
  fall back to pure persistence (last observation value).
- Long-lag: if n_rows < 53 or the closest analogue is more than 21 days from the
  target analogue date, fall back to persistence.
- Safety: if prediction is not finite or negative, use median of all observations.

Deviation from parent: The parent used pure persistence for short-lag origins.
This version applies a seasonal ratio to account for the typical week-over-week
increase during the rising phase of flu season (Oct-Dec), reducing systematic
under-prediction.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task.json for target_end_date
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)
    last_obs_date = df["date"].iloc[-1]
    last_obs_value = float(df["admissions"].iloc[-1])

    # Compute target_lag_days: gap between last observation and target
    target_lag_days = (target_end_date - last_obs_date).days

    if target_lag_days <= 14:
        # Short-lag: seasonal-ratio adjusted forecast
        # Anchor 1: closest observation to (last_obs_date - 364 days)
        anchor1 = last_obs_date - pd.Timedelta(days=364)
        date_diffs1 = (df["date"] - anchor1).abs()
        min_diff_idx1 = int(date_diffs1.idxmin())
        min_diff_days1 = int(date_diffs1.iloc[min_diff_idx1].days)
        last_year_recent = float(df.loc[min_diff_idx1, "admissions"])

        # Anchor 2: closest observation to (target_end_date - 364 days)
        anchor2 = target_end_date - pd.Timedelta(days=364)
        date_diffs2 = (df["date"] - anchor2).abs()
        min_diff_idx2 = int(date_diffs2.idxmin())
        min_diff_days2 = int(date_diffs2.iloc[min_diff_idx2].days)
        last_year_target = float(df.loc[min_diff_idx2, "admissions"])

        # Check conditions for using the seasonal ratio
        if min_diff_days1 <= 21 and min_diff_days2 <= 21 and last_year_recent > 0:
            ratio = last_obs_value / last_year_recent
            if 0.2 <= ratio <= 5.0:
                prediction = ratio * last_year_target
            else:
                # Ratio out of reasonable range, fall back to persistence
                prediction = last_obs_value
        else:
            # Anchors too far off or zero denominator, fall back to persistence
            prediction = last_obs_value
    else:
        # Long-lag: damped seasonal blend (parent logic)
        if n_rows < 53:
            # Fallback: insufficient history for reliable analogue
            prediction = last_obs_value
        else:
            analogue_date = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - analogue_date).abs()
            min_diff_idx = int(date_diffs.idxmin())
            min_diff_days = int(date_diffs.iloc[min_diff_idx].days)

            if min_diff_days > 21:
                # Fallback: no close analogue match
                prediction = last_obs_value
            else:
                analogue_value = float(df.loc[min_diff_idx, "admissions"])
                recent_level = last_obs_value
                prediction = 0.6 * recent_level + 0.4 * analogue_value

    # Safety: ensure prediction is finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = float(df["admissions"].median())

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
