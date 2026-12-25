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

sample_id: n029. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n013-d001", "hypothesis": "Linear trend extrapolation overshoots when the series is decelerating near a seasonal peak. A damping factor φ=0.85 reduces the effective multi-step slope by ~21% for a 2-week horizon, preventing overshoot while preserving directional signal. Expected effect: reduced over-prediction on origins where the series is past its inflection point.", "implementation_instructions": "Read task.json and history.csv as in the parent. In the short-lag branch: compute OLS slope and intercept on the last 6 observations as in the parent. Replace x_pred = n + steps - 1 with a damped x: x_pred = (n - 1) + sum(φ**k for k in range(1, steps + 1)) where φ = 0.85. For steps=2 this gives x_pred = (n-1) + 0.85 + 0.7225 = (n-1) + 1.5725 instead of (n-1) + 2. Compute trend_pred = intercept + slope * x_pred. Keep the 0.5/0.5 blend with seasonal naive unchanged. All other branches remain the same. Fallback: if steps = 0 (target same week as last obs), x_pred = n-1 and prediction equals the last observation (no extrapolation). If len(df) < 3, use seasonal naive or mean as in parent.", "rationale": "The parent extrapolates the full OLS slope for `steps` weeks beyond the last observation (x_pred = n + steps - 1). In the short_lag case, the recent values [30,30,70,130,89,142] show non-monotonic movement (dip at 89 before rising to 142), suggesting the linear trend may overstate the forward trajectory. Damping the slope for multi-step extrapolation naturally captures deceleration.", "title": "Damped trend extrapolation (φ=0.85)", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-10-26"], "expected": "Short-lag branch (lag=14). Damped trend pred ≈ 175 (vs parent's ~184) because the effective slope is reduced. With 50/50 blend and seasonal=459: prediction ≈ 317, lower than parent's ~322, reflecting reduced overshoot from the decelerating recent trajectory."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 30}, {"date": "2024-10-12", "admissions": 30}, {"date": "2024-10-19", "admissions": 70}, {"date": "2024-10-26", "admissions": 130}, {"date": "2024-11-02", "admissions": 89}, {"date": "2024-11-09", "admissions": 142}], "calendar_rows": [{"date": "2023-11-25", "admissions": 459}, {"date": "2023-11-11", "admissions": 231}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 511.4208163265307. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Blend Corrected Trend with Seasonal Naive Anchor

Mechanism:
- Short-lag branch (target within 28 days of last observation, >= 3 rows):
  1. Fit OLS linear regression to the last 6 observations (minimum 3).
  2. Compute corrected trend prediction: steps = target_lag_days // 7,
     predict at x = n + steps - 1 (accounts for actual multi-week lag).
  3. Compute seasonal naive: find the row closest to target_end_date - 364 days
     with ±14 day tolerance.
  4. If seasonal row found: prediction = 0.5 * trend_pred + 0.5 * seasonal_naive.
     If not found: use pure trend prediction.
  5. If fewer than 3 rows for trend: use seasonal naive alone; if no seasonal
     match, use mean of all rows.

- Long-lag branch (target more than 28 days from last observation):
  Seasonal naive with ±14 day tolerance, falling back to interpolation between
  nearest rows, day-of-year matching, or overall mean (same as parent).

Applicability:
- During active flu seasons, pure trend extrapolation can overshoot (near peak)
  or undershoot (still rising toward a high peak). The seasonal naive provides
  a robust anchor from prior-year intensity. The 50/50 blend hedges against
  both over- and under-prediction from either method alone.

No material deviation from the planner direction.
"""

import json
import os
import numpy as np
import pandas as pd
from datetime import timedelta


def find_seasonal_naive(df, target_end_date):
    """Find the seasonal naive value: row closest to target - 364 days, ±14 day tolerance.
    Returns None if no row is within tolerance."""
    target_minus_52w = target_end_date - timedelta(days=364)

    if len(df) == 0:
        return None

    date_diff_days = (df["date"] - target_minus_52w).dt.days.abs()
    closest_idx = date_diff_days.idxmin()
    closest_diff = int(date_diff_days.loc[closest_idx])

    if closest_diff <= 14:
        return float(df.loc[closest_idx, "admissions"])
    return None


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_obs_date).days

        if target_lag_days <= 28 and len(df) >= 3:
            # Short-lag: corrected trend + seasonal naive blend
            n = min(6, len(df))
            recent = df.iloc[-n:]
            y = recent["admissions"].values.astype(float)
            x = np.arange(n, dtype=float)

            # OLS: y = intercept + slope * x
            slope, intercept = np.polyfit(x, y, 1)

            # Corrected trend: account for actual multi-week lag
            steps = max(0, target_lag_days // 7)
            x_pred = n + steps - 1
            trend_pred = intercept + slope * x_pred

            # Seasonal naive anchor
            seasonal_naive = find_seasonal_naive(df, target_end_date)

            if seasonal_naive is not None:
                prediction = 0.5 * trend_pred + 0.5 * seasonal_naive
            else:
                prediction = trend_pred

        elif target_lag_days <= 28 and len(df) < 3:
            # Fewer than 3 rows: use seasonal naive or mean
            seasonal_naive = find_seasonal_naive(df, target_end_date)
            if seasonal_naive is not None:
                prediction = seasonal_naive
            else:
                prediction = float(df["admissions"].mean())

        else:
            # Long-lag: seasonal naive (same logic as parent)
            if len(df) >= 3:
                seasonal_naive = find_seasonal_naive(df, target_end_date)
                if seasonal_naive is not None:
                    prediction = seasonal_naive
                elif len(df) >= 53:
                    # No row within ±14 days: interpolate between nearest rows
                    target_minus_52w = target_end_date - timedelta(days=364)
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
