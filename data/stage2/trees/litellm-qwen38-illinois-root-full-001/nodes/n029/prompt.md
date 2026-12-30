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

sample_id: n029. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n013-d001", "hypothesis": "During flu onset, weekly admissions grow approximately exponentially rather than linearly. Fitting a log-linear model to the last 4-6 weeks (when values exceed a minimum threshold) captures the accelerating trajectory better than a linear fit, reducing under-prediction during rapid ramp-up. Expected to improve MAE on origins where the season is in its growth phase.", "implementation_instructions": "1. Read task.json and history.csv as in parent.\n2. Compute lag_days. If lag_days > 28, use parent's long-lag logic unchanged.\n3. If lag_days <= 28 and len(df) >= 4:\n   a. Take the last min(6, len(df)) observations. Let y = their admissions values.\n   b. If at least 4 of these values are >= 5: fit log-linear model y = exp(a + b*x) using numpy polyfit on (x, log(y)) where x = 0,1,...,n-1. If b > 0 (accelerating), compute trend_exp = exp(a + b * x_target) where x_target = (target_end_date - first_date_in_window).days / 7.0.\n   c. Find seasonal analogue: observation closest to (target_end_date - 364 days) within ±14 days.\n   d. If seasonal found: forecast = 0.6 * trend_exp + 0.4 * seasonal. Else: forecast = trend_exp. Clamp to max(0, forecast).\n   e. If fewer than 4 values >= 5 or polyfit fails: fall back to parent's linear trend + seasonal blend.\n4. If lag_days <= 28 and len(df) < 4: use parent's logic (persistence or linear on available points).\n5. Fallback for empty df: forecast = 0.0. All forecasts clamped to max(0, value).", "rationale": "In the short_lag case, the last 6 values are (2,1,5,12,27,34). A linear fit gives slope≈5.7/week, predicting ~39 at target. But the last 4 values (5,12,27,34) show near-constant multiplicative growth (~2x/week). A log-linear fit yields a steeper effective slope, predicting ~79 before seasonal blend, vs ~39 for linear. The parent's linear trend systematically under-predicts during acceleration.", "title": "Exponential Growth Trend for Short-Lag", "check": {"case_id": "short_lag", "observation_dates": ["2024-11-09", "2024-11-02", "2024-10-26"], "expected": "Exponential branch taken: last 4 observations (12, 27, 34 and the preceding 5) all >= 5, so log-linear fit is attempted. The fit yields positive slope b > 0 (values are accelerating). Forecast = 0.6 * exp(a + b*x_target) + 0.4 * 102, which exceeds the last observation (34) and is positive and finite."}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 226.25355102040817. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
#!/usr/bin/env python3
"""
Seasonal-Anchored Trend for one-week-ahead forecasting of weekly Illinois
influenza hospital admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observation_date).days
- If lag_days <= 28 and len(df) >= 2 (short-lag):
  (1) Compute trend: take last 6 observations, fit linear regression
      (numpy polyfit degree 1) with x = week index (0-based), y = admissions.
      Extrapolate to x = (target_end_date - first_date_in_window).days / 7.
      Clamp to max(0, result).
  (2) Find the observation in history closest to (target_end_date - 364 days)
      within ±14 day tolerance. If found, set seasonal = that observation's
      admissions value. If not found, set seasonal = None.
  (3) If seasonal is not None: final = 0.6 * trend + 0.4 * seasonal,
      clamped to max(0, result). If seasonal is None: final = trend.
- If lag_days <= 28 and len(df) == 1: use the single value.
- If lag_days > 28 (long-lag): keep parent's annual analogue logic unchanged
  (±7 day, then ±14 day, then same-month prior-year median, then overall median).
- Fallback: if polyfit fails (e.g., all y values identical), use persistence
  (last observed value).

The seasonal analogue encodes the expected seasonal level from the prior year,
which a pure linear trend may underestimate when the flu season is ramping up
along a trajectory similar to the prior year. Blending 0.6 trend + 0.4 seasonal
captures both the recent momentum and the seasonal context.
"""

import json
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

    if len(df) == 0:
        forecast = 0.0
    else:
        last_obs_date = df.iloc[-1]["date"]
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28 and len(df) >= 2:
            # Short-lag: trend + seasonal blend
            n = min(6, len(df))
            window = df.iloc[-n:].reset_index(drop=True)

            y = window["admissions"].values.astype(float)
            first_date = window.iloc[0]["date"]
            x = np.arange(n, dtype=float)

            # Fit linear regression
            try:
                coeffs = np.polyfit(x, y, 1)
                slope, intercept = coeffs
                x_target = (target_end_date - first_date).days / 7.0
                trend = slope * x_target + intercept
                trend = max(0.0, float(trend))
            except Exception:
                # Fallback: persistence (last observed value)
                trend = max(0.0, float(df.iloc[-1]["admissions"]))

            # Find seasonal analogue: observation closest to target_end_date - 364 days
            anchor = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - anchor).abs()
            mask = date_diffs <= pd.Timedelta(days=14)

            if mask.any():
                candidates = df[mask]
                closest_idx = (candidates["date"] - anchor).abs().idxmin()
                seasonal = float(df.loc[closest_idx, "admissions"])
                forecast = 0.6 * trend + 0.4 * seasonal
            else:
                # No seasonal analogue found, fall back to pure trend
                forecast = trend

            forecast = max(0.0, float(forecast))

        elif lag_days <= 28 and len(df) == 1:
            # Only one observation, use it
            forecast = max(0.0, float(df.iloc[-1]["admissions"]))

        else:
            # Long-lag: annual analogue logic (parent's approach)
            anchor = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - anchor).abs()

            forecast = None

            # Try ±7 days first
            mask_7 = date_diffs <= pd.Timedelta(days=7)
            if mask_7.any():
                candidates = df[mask_7]
                closest_idx = (candidates["date"] - anchor).abs().idxmin()
                forecast = float(df.loc[closest_idx, "admissions"])
            else:
                # Try ±14 days
                mask_14 = date_diffs <= pd.Timedelta(days=14)
                if mask_14.any():
                    candidates = df[mask_14]
                    closest_idx = (candidates["date"] - anchor).abs().idxmin()
                    forecast = float(df.loc[closest_idx, "admissions"])
                else:
                    # Fallback: median of observations in the same month of the prior year
                    target_month = target_end_date.month
                    prior_year = target_end_date.year - 1

                    month_mask = (df["date"].dt.month == target_month) & (
                        df["date"].dt.year == prior_year
                    )
                    if month_mask.any():
                        forecast = float(df.loc[month_mask, "admissions"].median())
                    else:
                        # Last resort: overall median
                        forecast = (
                            float(df["admissions"].median()) if len(df) > 0 else 0.0
                        )

            forecast = max(0.0, float(forecast))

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
