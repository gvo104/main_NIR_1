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

sample_id: n083. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n040-d001", "hypothesis": "The raw seasonal anchor from last year may be misaligned in level if this year's season has different intensity. Scaling the anchor by the ratio of the current 4-week mean to last year's same-calendar 4-week mean corrects for year-to-year intensity differences, reducing over-prediction when this year is weaker (as in the short_lag case where recent mean≈92 vs last year's≈550).", "implementation_instructions": "1. Read history.csv and task.json; sort by date; align to target_end_date. 2. Compute lag_days and find seasonal_anchor (row closest to target_end_date - 364 days; gap ≤ 21 days, else None). 3. Compute ratio: a. current_mean = mean of last 4 admissions (if len < 4, use all available). b. Find all rows with |date - (target_end_date - 364 days)| ≤ 21 days; compute ly_mean = their mean. c. If ly_mean > 0 and finite: ratio = current_mean / ly_mean, clipped to [0.3, 3.0]. adjusted_anchor = anchor * ratio. d. If ly_mean == 0, not finite, or no rows in window: adjusted_anchor = anchor (fallback). 4. For lag_days <= 28: a. n = min(6, len(df)); if n < 3, forecast = last_obs if adjusted_anchor is None else 0.8*last_obs + 0.2*adjusted_anchor. b. Fit OLS on last n; if slope > 0 and R2 >= 0.3: h = lag_days/7.0; trend = intercept + slope*((n-1)+h); forecast = 0.5*trend + 0.5*adjusted_anchor (or trend if no anchor). c. Else fallback: 0.8*last_obs + 0.2*adjusted_anchor (or last_obs). 5. For lag_days > 28: forecast = 0.2*last_obs + 0.8*adjusted_anchor (or last_obs). 6. Clip to finite nonnegative; write prediction.json. Fallback: if len(df)==0, forecast=0.0.", "rationale": "In the short_lag case, recent admissions (53,17,135,113,101,347; 4-week mean≈92) are far below last year's same period (calendar rows show 462 and 701 around Nov 2023). The parent's 50/50 blend with the raw anchor (701) pulls the forecast up to ~524, likely over-predicting a much weaker season.", "title": "Intensity-ratio-scaled seasonal anchor", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-10-26", "2023-11-25"], "expected": "Current 4-week mean ≈ 92 (from 17,135,113,101). Last year's same-period rows (around 2023-11-24) include 2023-11-25=701 and 2023-11-11=462; ly_mean > 400. Ratio ≈ 92/500 ≈ 0.18, clipped to 0.3. Adjusted anchor = 701*0.3 ≈ 210, well below raw 701. Forecast = 0.5*trend + 0.5*210 ≈ 278, substantially below parent's ~524."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 355.23586258503406. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Damped short-horizon trend with seasonal anchor for weekly Florida influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json; sort by date and align all calculations to target_end_date.
  2. Compute lag_days = (target_end_date - last_obs_date).days.
  3. Find the seasonal anchor as the row closest to (target_end_date - 364 days);
     if the date gap exceeds 21 days, set anchor = None.
  4. For lag_days <= 28:
     a. n = min(6, len(df)); if n < 3, use parent fallback: last_obs if anchor is None,
        otherwise 0.8*last_obs + 0.2*anchor.
     b. Fit OLS on the last n admissions with x = 0..n-1.
     c. If Sxx == 0, SS_tot == 0, slope is nonfinite, or slope <= 0, use the same parent fallback.
     d. If R2 >= 0.3, compute h = lag_days/7.0; if h > 0 use
        damped_increment = 0.9*(1 - 0.9**h)/(1 - 0.9), else 0; if nonfinite, use h.
     e. trend = intercept + slope * ((n-1) + damped_increment).
     f. forecast = 0.5*trend + 0.5*anchor when anchor exists, else trend.
  5. For lag_days > 28: keep the parent long branch: 0.2*last_obs + 0.8*anchor,
     or last_obs if anchor is None.
  6. Clip the result to finite nonnegative and write ./working/prediction.json.

Deviation from parent: The parent used undamped extrapolation with x_target = (n-1) + lag_days/7.0,
which can overshoot when the last week jumps sharply but the jump is not yet a sustained level.
This version damps the slope increment using a geometric damping factor phi=0.9, so the effective
extrapolation distance is (1 - phi^h)/(1 - phi) instead of h. For h=2 this gives 1.9 instead of 2.0,
reducing overshoot while retaining the seasonal anchor blend.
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

    # Handle edge case: empty or single-row history
    if len(df) == 0:
        forecast = 0.0
    elif len(df) == 1:
        forecast = float(df.iloc[-1]["admissions"])
        if not np.isfinite(forecast) or forecast < 0:
            forecast = 0.0
    else:
        # Last observation
        last_obs = df.iloc[-1]
        last_obs_date = last_obs["date"]
        last_obs_val = float(last_obs["admissions"])

        # Compute lag_days
        lag_days = (target_end_date - last_obs_date).days

        # Find seasonal anchor = row closest to (target_end_date - 364 days)
        seasonal_target = target_end_date - pd.Timedelta(days=364)
        date_diffs = (df["date"] - seasonal_target).abs()
        idx = date_diffs.idxmin()
        seasonal_analogue_val = float(df.loc[idx, "admissions"])
        seasonal_gap = int(date_diffs.min().days)

        if seasonal_gap > 21:
            seasonal_analogue_val = None

        # Determine forecast based on lag
        if lag_days <= 28:
            # Short-lag: try damped trend extrapolation
            n = min(6, len(df))

            if n < 3:
                # Fallback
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
                    # Degenerate case
                    if seasonal_analogue_val is None:
                        forecast = last_obs_val
                    else:
                        forecast = 0.8 * last_obs_val + 0.2 * seasonal_analogue_val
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

                    if (not np.isfinite(slope)) or slope <= 0 or r_squared < 0.3:
                        # Fallback
                        if seasonal_analogue_val is None:
                            forecast = last_obs_val
                        else:
                            forecast = 0.8 * last_obs_val + 0.2 * seasonal_analogue_val
                    else:
                        # Damped trend extrapolation
                        h = lag_days / 7.0
                        if h > 0:
                            phi = 0.9
                            damped_increment = phi * (1.0 - phi**h) / (1.0 - phi)
                            if not np.isfinite(damped_increment):
                                damped_increment = h
                        else:
                            damped_increment = 0.0

                        trend = intercept + slope * ((n - 1) + damped_increment)

                        if seasonal_analogue_val is None:
                            forecast = trend
                        else:
                            forecast = 0.5 * trend + 0.5 * seasonal_analogue_val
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
