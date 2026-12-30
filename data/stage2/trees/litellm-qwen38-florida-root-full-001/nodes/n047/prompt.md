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

sample_id: n047. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n022-d001", "hypothesis": "During the rising phase of flu season, the seasonal ratio captures the year-over-year intensity but not the within-season acceleration. Adding half the 3-week linear trend to the ratio forecast should reduce under-prediction on short-lag origins during sharp rises (like Oct-Nov), improving MAE by 5-20 points on the 28 short-lag origins.", "implementation_instructions": "Read history.csv and task.json as in parent. For short-lag (target_lag_days <= 14): (1) Compute the seasonal ratio forecast exactly as the parent does (find last_year_recent, last_year_target, compute ratio, prediction_ratio = ratio * last_year_target). If ratio guards fail, fall back to persistence as in parent. (2) Find the observation closest to (last_obs_date - 21 days) as obs_3wk_ago. If within 14 days of that anchor, compute trend = (last_obs_value - obs_3wk_ago_value) / 3.0. (3) Compute trend_adjustment = 0.5 * trend, capped at 0.3 * prediction_ratio (to prevent over-correction when ratio is small). (4) prediction = prediction_ratio + trend_adjustment. (5) If obs_3wk_ago not found within 14 days, use prediction_ratio unchanged (parent behavior). Long-lag branch: use seasonal-phase-aware blend from direction 1 (0.3/0.7 when phase-mismatch, else 0.6/0.4). Fallback: if prediction not finite or negative, use median. Safety: clamp prediction to [0, infinity].", "rationale": "In the short_lag fixed input, admissions jumped from 101 (2024-11-02) to 347 (2024-11-09), a 3.4x increase in one week. The ratio forecast (≈526) captures the seasonal shape but the 3-week trend of +70.7/week suggests the target week (2024-11-23) may be even higher. The parent's pure ratio does not account for this acceleration.", "title": "Trend-augmented seasonal ratio for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-10-19", "2023-11-25"], "expected": "Last obs 347 (2024-11-09), obs 3wk ago 135 (2024-10-19), trend=(347-135)/3≈70.7. Ratio forecast≈526.5. Trend adjustment=0.5*70.7≈35.3. Final≈561.8, which exceeds parent's ratio-only forecast of ≈526.5"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}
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
