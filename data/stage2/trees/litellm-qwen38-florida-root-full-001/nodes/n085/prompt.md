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

sample_id: n085. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n041-d001", "hypothesis": "The seven 161-203-day origins forecast months after the last release. The parent ratio uses one current week and one prior week, which is unstable when the prior denominator is low. Use a four-week ratio only when the point ratio is not extreme; otherwise fall back to the parent 0.2/0.8 blend. This should reduce long-lag variance and MAE on origins where spring weeks produce noisy YoY ratios.", "implementation_instructions": "Read and sort inputs; handle empty and single-row cases as in parent. Compute lag_days. For lag_days <= 28 retain the parent short-lag logic unchanged. For lag_days > 28: find target anchor a nearest target_end_date minus 364 days within 21 days; if missing, forecast=last_obs and write. Find prior_last nearest last_obs_date minus 364 days within 21 days. If prior_last is missing, nonfinite, or <=0, set point_ratio=1. Otherwise point_ratio=last_obs/prior_last. If point_ratio is nonfinite, missing, or outside [0.67,1.5], use the parent fixed long-lag blend forecast=0.2*last_obs+0.8*a. If point_ratio is inside the guard, compute current_mean as the mean of the last up to 4 rows ending at last_obs. For each date in that current window find the nearest row to date minus 364 days within 21 days and collect admissions. If fewer than one prior value is found or prior_mean <=0 or nonfinite, use the fixed blend. Otherwise ratio=current_mean/prior_mean, clip to [0.67,1.5], set shrunk=1+(ratio-1)/3, and forecast=0.2*last_obs+0.8*shrunk*a. Fallbacks: zero prior denominator gives ratio=1 or fixed blend as stated; missing anchor gives last_obs; nonfinite values give last_obs or fixed blend. Clip final to finite nonnegative and write ./working/prediction.json.", "rationale": "The supplied long_lag case has last observation 266 on 2024-04-27 and prior-year reference 137 on 2023-04-29, giving a point ratio of about 1.94, while the target anchor is 652 on 2023-11-18; the point ratio is extreme because of the small spring denominator.", "title": "Guarded four-week long-lag YoY scaling", "check": {"case_id": "long_lag", "observation_dates": ["2024-04-27", "2023-04-29", "2023-11-18"], "expected": "lag_days=203 selects the long-lag branch; point ratio 266/137=1.94 exceeds 1.5, so the guard uses the fixed blend 0.2*266+0.8*652=574.8, finite nonnegative."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 364.24498634490294. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Shrunk year-over-year scaling for long-lag anchor in weekly Florida influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json; sort by date.
  2. Compute lag_days = (target_end_date - last_obs_date).days.
  3. For short-lag (lag_days <= 28): retain the parent's trend-extrapolated persistence logic.
     - Fit OLS on last min(6, n) observations.
     - If R² >= 0.3 and slope > 0, blend 50/50 with seasonal analogue.
     - Otherwise fall back to 0.8*last_obs + 0.2*seasonal_analogue.
  4. For long-lag (lag_days > 28): apply shrunk year-over-year scaling.
     - Find target anchor a = row closest to (target_end_date - 364 days).
       If gap > 21 days, a = None.
     - Find s = row closest to (last_obs_date - 364 days).
       If gap > 21 days or s <= 0, set ratio = 1.
     - Otherwise ratio = last_obs_val / s, clipped to [0.5, 2.0].
     - shrunk = 1 + (ratio - 1) / 3.0
     - If a is None: forecast = last_obs_val.
     - Else: forecast = 0.2 * last_obs_val + 0.8 * (shrunk * a).
  5. Clip final forecast to finite nonnegative. Write ./working/prediction.json.

Applicability: All 35 rolling forecast origins. The shrunk YoY scaling is only active
for long-lag origins (lag_days > 28) where same-calendar anchors are available.

Deviation from parent: The parent used a fixed 0.2/0.8 blend of last_obs and seasonal
analogue for long-lag origins. This direction adds a data-driven scaling factor derived
from the ratio of the current observation to its same-calendar-date prior-year value,
shrunk toward 1 by a factor of 1/3, and applied multiplicatively to the seasonal anchor.
This captures season intensity changes that the fixed blend discards.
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

    # Handle edge case: empty history
    if len(df) == 0:
        forecast = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": forecast}, f)
        return

    # Handle edge case: single row
    if len(df) == 1:
        forecast = float(df.iloc[-1]["admissions"])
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
        # Short-lag: trend extrapolation (parent logic)
        n = min(6, len(df))

        if n < 3:
            # Fallback to parent blend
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
                    # Fallback to parent blend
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
        # Long-lag: shrunk year-over-year scaling
        # Find target anchor a = row closest to (target_end_date - 364 days)
        # (This is the same as seasonal_analogue_val computed above)
        if seasonal_analogue_val is None:
            # Missing target anchor: fall back to last_obs
            forecast = last_obs_val
        else:
            a = seasonal_analogue_val

            # Find s = row closest to (last_obs_date - 364 days)
            s_target = last_obs_date - pd.Timedelta(days=364)
            s_date_diffs = (df["date"] - s_target).abs()
            s_idx = s_date_diffs.idxmin()
            s_val = float(df.loc[s_idx, "admissions"])
            s_gap = int(s_date_diffs.min().days)

            if s_gap > 21 or s_val <= 0:
                ratio = 1.0
            else:
                ratio = last_obs_val / s_val
                if not np.isfinite(ratio):
                    ratio = 1.0
                else:
                    ratio = np.clip(ratio, 0.5, 2.0)

            # Shrunk ratio
            shrunk = 1.0 + (ratio - 1.0) / 3.0

            # Final forecast
            forecast = 0.2 * last_obs_val + 0.8 * (shrunk * a)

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
