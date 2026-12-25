# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly California influenza hospital admissions.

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
- 2022-10-01,68
- 2022-10-08,92
- 2022-10-15,87
- 2024-04-13,178
- 2024-04-20,154
- 2024-04-27,151

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n047. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n022-d001", "hypothesis": "For lags greater than 28 days, the last four observations may come from a different season and add off-season bias to a November forecast. Using only the calendar-matched 52-week-ago value should reduce MAE on the 7 long-lag origins when the latest observation is many months before target, while leaving the 28 short-lag origins unchanged.", "implementation_instructions": "Read ./input/task.json and ./input/history.csv; sort by date. Compute target_lag_days = (target_end_date - last_obs_date).days. If target_lag_days <= 28: retain the parent persistence branch, using the last admissions value and falling back to the mean of the last 4 valid values if needed. If target_lag_days > 28: compute seasonal_val using the parent seasonal lookup: nearest row to target_end_date - 364 days if within 14 days; otherwise linear interpolation between nearest rows on either side if available, then nearest one-sided row; if fewer than 53 rows, use day-of-year matching with wrap-around. If seasonal_val cannot be determined, fall back to the last observation, then the overall mean, then 0. Set prediction = seasonal_val and do not compute or blend a current_level. If history is empty or all values invalid, prediction = 0. Clamp to a finite nonnegative number and write ./working/prediction.json.", "rationale": "n022's aggregate MAE 516.654 is slightly above n010's 516.028, and the long_lag fixed input has last observation 2024-04-27=151, 203 days before target, while the seasonal anchor 2023-11-18=360 is available.", "title": "Long-lag pure calendar-matched seasonal analog", "check": {"case_id": "long_lag", "observation_dates": ["2023-11-18", "2024-04-27"], "expected": "long-lag branch: target_lag_days=203; seasonal anchor=360 from 2023-11-18; prediction=360; 2024-04-27=151 is not used in the forecast."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 175}, {"date": "2024-03-30", "admissions": 181}, {"date": "2024-04-06", "admissions": 150}, {"date": "2024-04-13", "admissions": 178}, {"date": "2024-04-20", "admissions": 154}, {"date": "2024-04-27", "admissions": 151}], "calendar_rows": [{"date": "2023-11-18", "admissions": 360}, {"date": "2023-04-29", "admissions": 26}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 516.6542857142857. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Seasonal-current blend for long-lag origins.

Mechanism:
- Compute target_lag_days = (target_end_date - last_observation_date).days.
- If target_lag_days <= 28 (short-lag): prediction = the last observation value
  (persistence). Fallback: if the last observation is NaN, use the mean of the
  last 4 available values.
- If target_lag_days > 28 (long-lag): blend the seasonal value (60%) with the
  current season's recent level (40%):
    (a) seasonal_val: find the row closest to target_end_date - 364 days.
        If within 14 days, use that row's value. Otherwise, mean of nearest
        rows on either side. If fewer than 53 rows, use day-of-year matching.
    (b) current_level: mean of the last min(4, len(df)) observations.
    (c) prediction = 0.6 * seasonal_val + 0.4 * current_level.
    Fallbacks: if seasonal_val cannot be determined, use current_level alone.
    If current_level has fewer than 1 valid observation, use seasonal_val alone.

Applicability: For long-lag origins (>28 days), the 52-weeks-ago value is
biased when the current season intensity differs from last year's. Blending
the seasonal value (60%) with the current season's recent level (40%) reduces
this bias. Expected effect: MAE reduction on the 7 long-lag origins (20% of
total), where the unadjusted seasonal value may over- or under-forecast.

No material deviation from the planner direction.
"""

import json
import os
import numpy as np
import pandas as pd
from datetime import timedelta


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Compute lag between last observation and target
    last_obs_date = df["date"].iloc[-1]
    target_lag_days = (target_end_date - last_obs_date).days

    if target_lag_days <= 28:
        # Short-lag branch: persistence (last observation)
        last_val = df["admissions"].iloc[-1]
        if pd.isna(last_val):
            # Fallback: mean of last 4 available values
            n_recent = min(4, len(df))
            prediction = float(df["admissions"].iloc[-n_recent:].mean())
        else:
            prediction = float(last_val)
    else:
        # Long-lag branch: blend seasonal value with current level

        # (a) Compute seasonal_val using 52-weeks-ago logic
        target_minus_52w = target_end_date - timedelta(days=364)
        seasonal_val = None

        if len(df) >= 53:
            # Main path: find the row closest to target_minus_52w
            date_diff_days = (df["date"] - target_minus_52w).dt.days.abs()
            closest_idx = date_diff_days.idxmin()
            closest_diff = int(date_diff_days.loc[closest_idx])

            if closest_diff <= 14:
                seasonal_val = float(df.loc[closest_idx, "admissions"])
            else:
                # No row within ±14 days: use mean of nearest rows on either side
                before = df[df["date"] < target_minus_52w]
                after = df[df["date"] > target_minus_52w]

                if len(before) > 0 and len(after) > 0:
                    val_before = float(before.iloc[-1]["admissions"])
                    val_after = float(after.iloc[0]["admissions"])
                    seasonal_val = (val_before + val_after) / 2.0
                elif len(before) > 0:
                    seasonal_val = float(before.iloc[-1]["admissions"])
                elif len(after) > 0:
                    seasonal_val = float(after.iloc[0]["admissions"])
                else:
                    seasonal_val = float(df["admissions"].mean())
        else:
            # Fallback for short history: day-of-year matching with wrap-around
            target_doy = target_end_date.dayofyear
            df_doy = df["date"].dt.dayofyear
            doy_diff = (df_doy - target_doy).abs()
            doy_diff_wrapped = np.minimum(doy_diff, 365 - doy_diff)

            mask = doy_diff_wrapped <= 10
            if mask.sum() > 0:
                seasonal_val = float(df.loc[mask, "admissions"].mean())
            else:
                seasonal_val = float(df["admissions"].mean())

        # (b) Compute current_level = mean of last min(4, len(df)) observations
        n_recent = min(4, len(df))
        recent_vals = df["admissions"].iloc[-n_recent:]
        valid_recent = recent_vals.dropna()

        if len(valid_recent) >= 1:
            current_level = float(valid_recent.mean())
        else:
            current_level = None

        # (c) Blend
        if seasonal_val is not None and current_level is not None:
            prediction = 0.6 * seasonal_val + 0.4 * current_level
        elif seasonal_val is not None:
            prediction = seasonal_val
        elif current_level is not None:
            prediction = current_level
        else:
            prediction = 0.0

    # Enforce nonnegative and finite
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
