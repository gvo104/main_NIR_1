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

sample_id: n041. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n019-d001", "hypothesis": "For 161-203-day origins, the current year's level relative to the same calendar date last year indicates season intensity that the parent's fixed blend discards. A shrunk, capped ratio applied to the 52-week target anchor should improve MAE on long-lag origins when same-calendar anchors are available and nonzero.", "implementation_instructions": "Read ./input/history.csv and ./input/task.json; sort by date and compute last_obs and lag_days=(target_end_date-last_obs_date).days. For lag_days<=28, retain the parent's short-lag trend/anchor logic unchanged. For lag_days>28: find target anchor a as the row closest to target_end_date-364 days; if the gap exceeds 21 days set a=None. Find s as the row closest to last_obs_date-364 days; if gap>21 or s<=0 set ratio=1. Otherwise ratio=last_obs/s, clip ratio to [0.5, 2.0], and if nonfinite set ratio=1. Compute shrunk=1+(ratio-1)/3.0. If a is None, forecast=last_obs. Otherwise forecast=0.2*last_obs+0.8*(shrunk*a). Fallbacks: empty history writes 0; one row writes that row; zero denominator s<=0 forces ratio=1; missing target anchor falls back to last_obs; clip final forecast to finite nonnegative and write ./working/prediction.json.", "rationale": "long_lag supplies last obs 2024-04-27=266, same-calendar prior 2023-04-29=137, and target-364 anchor 2023-11-18=652. Current spring is about 1.9x prior spring, while the parent uses only 0.2*266+0.8*652=574.8.", "title": "Shrunk year-over-year scaling for long-lag anchor", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-04-29", "2023-11-18"], "expected": "Long scaled branch active: 2024-04-27=266, 2023-04-29=137, 2023-11-18=652; ratio=266/137>1 so shrunk>1, forecast=0.2*266+0.8*(shrunk*652), finite nonnegative and >574.8."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 345.5348299319728. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Trend-extrapolated persistence component for weekly Florida influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json.
  2. Compute lag_days = (target_end_date - last_obs_date).days.
  3. Find seasonal_analogue = row closest to (target_end_date - 364 days).
     If the gap exceeds 21 days, set seasonal_analogue = None.
  4. For short-lag (lag_days <= 28):
     a. Take last n = min(6, len(df)) observations.
     b. Fit OLS linear regression (x = 0..n-1, y = admissions).
     c. Compute R².
     d. If n < 3, fall back to parent blend (alpha=0.8).
     e. If R² < 0.3 or slope < 0, fall back to parent blend (alpha=0.8).
     f. Else: x_target = (n-1) + lag_days/7.0; trend_forecast = intercept + slope * x_target.
     g. Blend: forecast = 0.5 * trend_forecast + 0.5 * seasonal_analogue_val.
     h. If seasonal_analogue is None: forecast = trend_forecast.
  5. For long-lag (lag_days > 28): use parent's approach (alpha=0.2 blend).
  6. Clip to [0, inf). Write to ./working/prediction.json.

Applicability: All 35 rolling forecast origins. The trend component is only active
for short-lag origins where recent momentum is informative.

Deviation from parent: The parent used a uniform alpha blend (0.8/0.2 for short-lag).
This direction replaces the persistence-only component with a linear trend extrapolation
when the recent trend is strong (R² >= 0.3, positive slope), blending it 50/50 with
the seasonal analogue. This captures seasonal ramp-up/ramp-down momentum that level-only
persistence discards.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open("./input/task.json") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Handle edge case: fewer than 2 rows
    if len(df) < 2:
        forecast = float(df.iloc[-1]["admissions"]) if len(df) == 1 else 0.0
        if not np.isfinite(forecast) or forecast < 0:
            forecast = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": forecast}, f)
        return

    # Last observation
    last_obs = df.iloc[-1]
    last_obs_date = last_obs["date"]
    last_obs_val = float(last_obs["admissions"])

    # Compute lag_days
    lag_days = (target_end_date - last_obs_date).days

    # Find seasonal_analogue = row closest to (target_end_date - 364 days)
    seasonal_target = target_end_date - pd.Timedelta(days=364)
    date_diffs = (df["date"] - seasonal_target).abs()
    idx = date_diffs.idxmin()
    seasonal_analogue_val = float(df.loc[idx, "admissions"])
    seasonal_gap = int(date_diffs.min().days)

    if seasonal_gap > 21:
        seasonal_analogue_val = None

    # Determine forecast based on lag
    if lag_days <= 28:
        # Short-lag: try trend extrapolation
        n = min(6, len(df))

        if n < 3:
            # Fallback to parent
            if seasonal_analogue_val is None:
                forecast = last_obs_val
            else:
                forecast = 0.8 * last_obs_val + 0.2 * seasonal_analogue_val
        else:
            # Fit OLS linear regression
            x = np.arange(n, dtype=float)
            y = df["admissions"].iloc[-n:].values.astype(float)

            x_mean = x.mean()
            y_mean = y.mean()
            Sxx = np.sum((x - x_mean) ** 2)
            Sxy = np.sum((x - x_mean) * (y - y_mean))

            if Sxx == 0:
                # Degenerate case (shouldn't happen with n >= 2)
                forecast = last_obs_val
            else:
                slope = Sxy / Sxx
                intercept = y_mean - slope * x_mean

                # Compute R²
                y_pred = intercept + slope * x
                SS_res = np.sum((y - y_pred) ** 2)
                SS_tot = np.sum((y - y_mean) ** 2)

                if SS_tot == 0:
                    r_squared = 0.0
                else:
                    r_squared = 1.0 - SS_res / SS_tot

                if r_squared < 0.3 or slope < 0:
                    # Fallback to parent
                    if seasonal_analogue_val is None:
                        forecast = last_obs_val
                    else:
                        forecast = 0.8 * last_obs_val + 0.2 * seasonal_analogue_val
                else:
                    # Trend extrapolation
                    x_target = (n - 1) + lag_days / 7.0
                    trend_forecast = intercept + slope * x_target

                    if seasonal_analogue_val is None:
                        forecast = trend_forecast
                    else:
                        forecast = 0.5 * trend_forecast + 0.5 * seasonal_analogue_val
    else:
        # Long-lag: parent's approach
        if seasonal_analogue_val is None:
            forecast = last_obs_val
        else:
            forecast = 0.2 * last_obs_val + 0.8 * seasonal_analogue_val

    # Ensure finite and nonnegative
    forecast = float(forecast)
    if not np.isfinite(forecast) or forecast < 0:
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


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
