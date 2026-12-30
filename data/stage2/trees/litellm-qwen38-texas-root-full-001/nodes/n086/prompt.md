# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Texas influenza hospital admissions.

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
- 2022-10-01,129
- 2022-10-08,225
- 2022-10-15,311
- 2024-04-13,208
- 2024-04-20,190
- 2024-04-27,150

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n086. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n042-d000", "hypothesis": "During rapid seasonal upturns the trend accelerates, so equal-weight OLS on 6 weeks underestimates the current trajectory. Exponential weighting (half-life 2 weeks) upweights recent observations, producing a steeper slope and higher trend estimate, which should reduce MAE on the 28 short-lag origins where the parent's 50/50 blend is anchored to a too-low trend.", "implementation_instructions": "Replace the equal-weight OLS in the short-lag branch with weighted OLS using exponential decay weights. Steps: (1) Take the last min(6, n) rows as before. (2) Assign weights w_i = 0.5^((k-1-i)/2) for i=0..k-1 (half-life 2 weeks, most recent gets weight 1.0). (3) Compute weighted x_mean, y_mean, Sxx_w = sum(w_i*(x_i-x_mean)^2), Sxy_w = sum(w_i*(x_i-x_mean)*(y_i-y_mean)). (4) slope = Sxy_w/Sxx_w (fallback slope=0, intercept=weighted_y_mean if Sxx_w==0). (5) intercept = weighted_y_mean - slope*weighted_x_mean. (6) Predict at x = k + weeks_to_target as before. (7) Clamp to nonnegative. (8) Blend 50/50 with seasonal_naive as in the parent. Fallback: if n<2, use last_obs as trend_estimate. If all weights produce Sxx_w==0, fall back to equal-weight OLS. Required inputs: history.csv, task.json (same as parent).", "rationale": "In the short_lag fixed input, the last 6 values are 2, 79, 46, 63, 95, 182. The parent's equal-weight OLS gives slope 27.57 and trend estimate 229.5 at x=8. The most recent three values (63, 95, 182) show clear acceleration that equal-weight OLS dilutes with the early low values (2, 79).", "title": "Exponentially-weighted OLS trend for short-lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "Trend estimate exceeds 229 (parent's equal-weight OLS), so blended forecast exceeds 382"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 79}, {"date": "2024-10-19", "admissions": 46}, {"date": "2024-10-26", "admissions": 63}, {"date": "2024-11-02", "admissions": 95}, {"date": "2024-11-09", "admissions": 182}], "calendar_rows": [{"date": "2023-11-25", "admissions": 534}, {"date": "2023-11-11", "admissions": 427}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 396.22122448979593. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Multi-week OLS trend with seasonal blend for weekly Texas influenza hospital admissions.

Mechanism:
- Compute the lag between the last published observation and target_end_date.
- Compute a seasonal naive forecast: the value from 364 days (52 weeks) before
  target_end_date, with fallback to the closest row within ±7 days, then to the
  last observation.
- If target_lag_days <= 14 (short-lag origins where recent data is from the same
  season): take the last min(6, n) rows, assign x = 0, 1, ..., k-1, fit OLS
  linear regression of admissions on x, and predict at x = k + weeks_to_target
  where weeks_to_target = target_lag_days / 7.0. Blend 50/50 with seasonal naive.
- If target_lag_days > 14 (long-lag origins where recent data is from a different
  season): use seasonal naive alone.

Applicability: During sustained seasonal transitions (autumn upturns), a multi-week
OLS slope captures the underlying trajectory while being less sensitive to anomalous
single weeks than a 2-point difference. Blending with the seasonal anchor prevents
over-extrapolation while the trend component captures momentum.

Control check: target_end_date=2024-11-23, last 6 rows:
  x = [0,1,2,3,4,5], y = [2,79,46,63,95,182]
  OLS slope ≈ 27.57/week, intercept ≈ 8.91
  weeks_to_target = 14/7 = 2.0, predict at x = 6+2 = 8
  trend_estimate ≈ 8.91 + 27.57*8 ≈ 229.5
  seasonal_naive = 534 (from 2023-11-25, closest to 2023-11-24)
  forecast = 0.5*229.5 + 0.5*534 ≈ 381.7 (below 445 as expected)
"""

import json
import math
import os

import numpy as np
import pandas as pd


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_obs_date = df.iloc[-1]["date"]
        last_obs = float(df.iloc[-1]["admissions"])
        target_lag_days = (target_end_date - last_obs_date).days

        # Compute seasonal_naive: value from 364 days before target_end_date
        target_364 = target_end_date - pd.Timedelta(days=364)

        # Try exact match first
        exact_mask = df["date"] == target_364
        if exact_mask.any():
            seasonal_naive = float(df.loc[exact_mask, "admissions"].iloc[0])
        else:
            # Fallback: closest row within ±7 days
            diffs = (df["date"] - target_364).abs()
            within_7 = diffs <= pd.Timedelta(days=7)
            if within_7.any():
                idx = diffs[within_7].idxmin()
                seasonal_naive = float(df.loc[idx, "admissions"])
            else:
                # Fallback: last observation
                seasonal_naive = float(df.iloc[-1]["admissions"])

        # Branch based on lag
        if target_lag_days <= 14:
            # Short-lag: multi-week OLS trend + seasonal blend
            if n >= 2:
                k = min(6, n)
                recent = df.iloc[-k:]
                x = np.arange(k, dtype=np.float64)
                y = recent["admissions"].values.astype(np.float64)

                # Manual OLS: slope = Sxy / Sxx, intercept = mean_y - slope * mean_x
                x_mean = x.mean()
                y_mean = y.mean()
                Sxx = np.sum((x - x_mean) ** 2)
                Sxy = np.sum((x - x_mean) * (y - y_mean))

                if Sxx > 0:
                    slope = Sxy / Sxx
                    intercept = y_mean - slope * x_mean
                else:
                    # All x values identical (shouldn't happen with k>=2)
                    slope = 0.0
                    intercept = y_mean

                weeks_to_target = max(0.0, float(target_lag_days)) / 7.0
                x_pred = float(k) + weeks_to_target
                trend_estimate = intercept + slope * x_pred
            else:
                # Fallback: if n < 2, use last_obs as trend_estimate
                trend_estimate = last_obs

            # Clamp to nonnegative
            trend_estimate = max(0.0, trend_estimate)

            prediction = 0.5 * trend_estimate + 0.5 * seasonal_naive
        else:
            # Long-lag: seasonal naive only
            prediction = seasonal_naive

    # Safety: ensure finite and nonnegative
    if not math.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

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
