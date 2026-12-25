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

sample_id: n026. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n012-d000", "hypothesis": "The linear trend extrapolated over 2 steps overshoots during flu peak/decline because admissions follow a nonlinear trajectory. Blending the trend estimate with the seasonal naive value (52 weeks before target) at equal weight dampens the overshoot, reducing MAE on the 28 short-lag origins where the parent currently extrapolates 2 steps ahead.", "implementation_instructions": "For short-lag origins (target_lag_days <= 28, len(df) >= 3): (1) Compute trend_pred as in the parent: fit OLS to last min(6, len(df)) observations, extrapolate to predict_x = n + (steps - 1) where steps = max(1, target_lag_days // 7). (2) Compute seasonal_naive: find the row closest to (target_end_date - 364 days) with tolerance ±14 days; if found within tolerance use its value, else use mean of nearest rows on either side; if history < 53 rows use day-of-year matching ±10 days. (3) prediction = 0.5 * trend_pred + 0.5 * seasonal_naive. Fallback: if seasonal_naive cannot be computed (no matching row at all), use trend_pred alone. Enforce nonnegative and finite as in parent. For long-lag origins, retain the parent's seasonal naive logic unchanged.", "rationale": "Ancestor n005 (1-step extrapolation, MAE 508.50) outperformed n012 (2-step corrected extrapolation, MAE 567.45), indicating that the longer linear extrapolation is too aggressive. The seasonal naive provides a stable anchor from the prior year's same calendar position, which the parent computes only in the long-lag branch but discards in the short-lag branch.", "title": "Blend linear trend with seasonal naive for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2023-11-25"], "expected": "Prediction equals 0.5 * trend_extrapolation + 0.5 * 459 (the value at 2023-11-25), yielding a value strictly between the trend estimate (~184) and 459, confirming both signals are combined."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 567.4522448979591. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Short-lag Linear Trend Extrapolation with Corrected Horizon and Seasonal Naive Fallback

Mechanism:
- When the target date is within 28 days of the last observation (short-lag),
  fit an OLS linear regression to the last 6 observations (minimum 3) and
  extrapolate to the correct future position matching target_end_date.
  Specifically, compute steps = max(1, target_lag_days // 7) and predict at
  x = n + (steps - 1), where n is the number of observations used. This ensures
  the linear trend is evaluated at the position corresponding to the actual
  target date rather than always one step beyond the last observation.
- When the target date is more than 28 days from the last observation
  (long-lag), fall back to seasonal naive: the value observed 52 weeks
  (364 days) before the target date, with ±14 day tolerance. If no row is
  within tolerance, use the mean of the nearest rows on either side. If
  history has fewer than 53 rows, use day-of-year matching with ±10 day
  wrap-around tolerance.
- If fewer than 3 rows available, use the mean of all rows.

Applicability:
- Short-lag origins benefit from trend extrapolation when the flu season
  is actively rising or declining. The corrected horizon ensures the
  prediction aligns with the actual target date, improving accuracy when
  the lag is 14 or 21 days (2 or 3 weeks beyond the last observation).
- Long-lag origins (where recent data is from a different season) use
  seasonal naive which relies on prior-year patterns.

Deviation from planner direction: None. The implementation follows the
direction exactly: steps = max(1, target_lag_days // 7), predict at
x = n + (steps - 1).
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

    last_obs_date = df["date"].iloc[-1]
    target_lag_days = (target_end_date - last_obs_date).days

    if target_lag_days <= 28 and len(df) >= 3:
        # Short-lag: linear trend extrapolation on last 6 (or fewer, min 3)
        n = min(6, len(df))
        recent = df.iloc[-n:]
        y = recent["admissions"].values.astype(float)
        x = np.arange(n, dtype=float)

        # OLS: y = intercept + slope * x
        slope, intercept = np.polyfit(x, y, 1)

        # Corrected horizon: extrapolate to match target_end_date
        steps = max(1, target_lag_days // 7)
        predict_x = n + (steps - 1)
        prediction = intercept + slope * predict_x
    else:
        # Long-lag or insufficient data: seasonal naive
        if len(df) >= 3:
            target_minus_52w = target_end_date - timedelta(days=364)

            if len(df) >= 53:
                # Main path: find the row closest to target_minus_52w
                date_diff_days = (df["date"] - target_minus_52w).dt.days.abs()
                closest_idx = date_diff_days.idxmin()
                closest_diff = int(date_diff_days.loc[closest_idx])

                if closest_diff <= 14:
                    prediction = float(df.loc[closest_idx, "admissions"])
                else:
                    # No row within ±14 days: use mean of nearest rows on either side
                    before = df[df["date"] < target_minus_52w]
                    after = df[df["date"] > target_minus_52w]

                    if len(before) > 0 and len(after) > 0:
                        val_before = float(before.iloc[-1]["admissions"])
                        val_after = float(after.iloc[0]["admissions"])
                        prediction = (val_before + val_after) / 2.0
                    elif len(before) > 0:
                        prediction = float(before.iloc[-1]["admissions"])
                    elif len(after) > 0:
                        prediction = float(after.iloc[0]["admissions"])
                    else:
                        prediction = float(df["admissions"].mean())
            else:
                # Fallback for shorter history: day-of-year matching with wrap-around
                target_doy = target_end_date.dayofyear
                df_doy = df["date"].dt.dayofyear
                doy_diff = (df_doy - target_doy).abs()
                doy_diff_wrapped = np.minimum(doy_diff, 365 - doy_diff)

                mask = doy_diff_wrapped <= 10
                if mask.sum() > 0:
                    prediction = float(df.loc[mask, "admissions"].mean())
                else:
                    prediction = float(df["admissions"].mean())
        else:
            # Fewer than 3 rows (shouldn't occur given data ranges)
            prediction = float(df["admissions"].mean())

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
