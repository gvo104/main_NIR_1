# Problem and execution contract

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly US influenza hospital admissions.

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
- 2022-10-01,891
- 2022-10-08,1276
- 2022-10-15,1618
- 2024-04-13,3957
- 2024-04-20,2860
- 2024-04-27,2337

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

# Independent sample

sample_id: n047. Implement the selected planner direction from the supplied parent. Your module docstring must explain the actual implementation and any necessary deviation.

# Selected planner direction

```json
{"direction_id": "n022-d001", "hypothesis": "A linear trend fit to all observations with exponential decay weights (half-life 4 weeks) captures current momentum using the full season trajectory for context while remaining stable for 14-day extrapolation. Unlike the parent's 5-point quadratic, the linear form avoids extrapolation blowup; unlike n010's 4-point unweighted fit, the exponential weighting makes the slope adaptive to the current phase. Expected effect: match or beat n010's MAE of 6139.4 by leveraging more data with recency sensitivity.", "implementation_instructions": "1. Read task.json for target_end_date; read history.csv, sort by date.\n2. Compute lag_days = (target_end_date - last_obs_date).days.\n3. Compute annual_analogue: find observation closest to (target_end_date - 364 days). Fallback: ISO week match; last resort: closest date. If not finite, set to persistence.\n4. If lag_days <= 28 (short-lag branch):\n   a. n = len(df). Compute x = (date - first_date).days as float array. y = admissions as float array.\n   b. Compute exponential weights: w[i] = exp(-0.6931 * (n-1-i) / 4.0) for i in 0..n-1 (half-life 4 weeks from the end).\n   c. Fit weighted least squares linear regression: minimize sum(w[i]*(y[i] - (a*x[i]+b))^2). Use numpy: xw = x*w, yw = y*w, xw2 = x*x*w, xyw = x*y*w; denom = sum(w)*sum(xw2) - sum(xw)^2. If denom < 1e-10, use unweighted polyfit(x,y,1). Else: slope = (sum(w)*sum(xyw) - sum(xw)*sum(yw))/denom; intercept = (sum(yw) - slope*sum(xw))/sum(w).\n   d. target_x = (target_end_date - first_date).days. trend_forecast = slope * target_x + intercept.\n   e. If slope < 0 and trend_forecast < weighted_mean: trend_forecast = weighted_mean. Clip to max(0, trend_forecast).\n   f. Blend: forecast = 0.8 * trend_forecast + 0.2 * annual_analogue.\n5. If lag_days > 28 (long-lag branch): retain parent logic. w_p = max(0.2, 1.0 - (lag-28)/150*0.8). forecast = w_p * persistence + (1-w_p) * annual.\n6. Fallbacks: if len(df) < 4, use unweighted linear on available (or mean if < 2). If non-finite, use persistence. Ensure output finite and >= 0.\n7. Write {\"prediction\": forecast} to ./working/prediction.json.", "rationale": "n010 (4-point linear, MAE 6139.4) outperformed the parent's quadratic (5-point, MAE 6543.8), showing that linearity is more stable for 14-day extrapolation. However, n010 discards all observations beyond the last 4. With 111 rows available at the short_lag origin, the full history provides seasonal context (e.g., the prior season's shape) that can stabilize the intercept while the exponential weights ensure the slope reflects current momentum.", "title": "Exponentially weighted linear trend on full history", "check": {"case_id": "short_lag", "observation_dates": ["2024-10-19", "2024-10-26", "2024-11-09"], "expected": "forecast > 2516 (last observed) and weighted slope > 50 admissions/week, since recent values (548, 1070, 2516) dominate the exponential weights and produce a strongly positive slope"}}
```

# Selected forecast check input

```json
{"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}
```

# Selected parent result

Validation succeeded on 35/35 origins. Parent MAE: 6543.796914285724. Lower is better.

Generate one new program that you expect to improve this parent.

# Selected parent implementation

```python
"""
Quadratic trend extrapolation for short-lag origins in weekly US influenza hospital admissions forecasting.

Mechanism:
  - For short-lag origins (lag_days <= 28), fit a quadratic (degree 2) polynomial
    to the last min(5, len(df)) observations and extrapolate to target_end_date.
    This captures curvature (acceleration/deceleration) during the influenza season.
    The quadratic extrapolation is blended with the annual analogue (0.75/0.25).
  - For long-lag origins (lag_days > 28), retain the parent's interpolated
    persistence-analogue blend.

  Short-lag branch:
    1. Take last min(5, len(df)) rows.
    2. Fit np.polyfit(x, y, 2) where x is days from first observation in window.
    3. Extrapolate to target_x = (target_end_date - first_date).days.
    4. If leading coefficient > 0 (accelerating): use quadratic value directly (clip to 0).
       If leading coefficient <= 0 (decelerating): use quadratic value, but if it is
       below 0 or below window mean, use window mean instead.
    5. Blend: forecast = 0.75 * quad_extrap + 0.25 * annual_analogue.

  Long-lag branch (parent logic):
    forecast = w_p * persistence + (1 - w_p) * annual_analogue
    where w_p interpolates linearly from 1.0 (at lag=28) to 0.2 (at lag=178+).

Fallbacks:
  - If history has 0 rows, prediction is 0.0.
  - If fewer than 4 rows available, use linear fit on available rows (parent's approach).
  - If quadratic extrapolation is non-finite or negative, clip to 0.
  - If condition number of Vandermonde matrix exceeds 1e6, fall back to linear fit.
  - If annual analogue cannot be computed, set equal to persistence.
  - Ensure output is finite and nonnegative.

Deviation note: The direction specifies using the last 5 observations with a quadratic
fit, which is a direct upgrade from the parent's 4-point linear fit. The blend weight
is adjusted to 0.75/0.25 to give more weight to the local quadratic model.
"""

import json
import os
import math
import numpy as np
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Edge case: no history
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Persistence: last observed value
    persistence = float(df["admissions"].iloc[-1])
    last_obs_date = df["date"].iloc[-1]

    # Compute lag in days
    lag_days = (target_end_date - last_obs_date).days

    # Compute annual analogue
    anchor = target_end_date - pd.Timedelta(days=364)

    if len(df) >= 53:
        # Main mechanism: find observation closest to anchor date
        date_diffs = (df["date"] - anchor).abs()
        closest_idx = date_diffs.idxmin()
        annual = float(df.loc[closest_idx, "admissions"])
    else:
        # Fallback for short history: match by ISO week-of-year
        target_iso = target_end_date.isocalendar()
        target_week = int(target_iso[1])
        target_year = int(target_iso[0])

        iso_cal = df["date"].dt.isocalendar()
        df["_iso_week"] = iso_cal["week"].astype(int)
        df["_iso_year"] = iso_cal["year"].astype(int)

        candidates = df[
            (df["_iso_week"] == target_week) & (df["_iso_year"] != target_year)
        ]

        if len(candidates) > 0:
            candidates = candidates.sort_values("date", ascending=False)
            annual = float(candidates.iloc[0]["admissions"])
        else:
            # Last resort: closest to anchor regardless
            date_diffs = (df["date"] - anchor).abs()
            closest_idx = date_diffs.idxmin()
            annual = float(df.loc[closest_idx, "admissions"])

    # If annual is somehow not finite, fall back to persistence
    if not math.isfinite(annual):
        annual = persistence

    # Branch based on lag
    if lag_days <= 28:
        # Short-lag branch: quadratic trend extrapolation
        n_window = min(5, len(df))
        window = df.iloc[-n_window:].reset_index(drop=True)

        if n_window < 4:
            # Not enough points for a meaningful quadratic; use linear on available rows
            if n_window < 2:
                trend_forecast = float(window["admissions"].mean())
            else:
                first_date = window["date"].iloc[0]
                x = (window["date"] - first_date).dt.days.values.astype(float)
                y = window["admissions"].values.astype(float)
                slope, intercept = np.polyfit(x, y, 1)
                target_x = float((target_end_date - first_date).days)
                trend_extrap = slope * target_x + intercept
                if trend_extrap < 0:
                    trend_extrap = 0.0
                window_mean = float(y.mean())
                if slope < 0 and trend_extrap < window_mean:
                    trend_extrap = window_mean
                trend_forecast = trend_extrap
        else:
            # Day indices relative to first observation in window
            first_date = window["date"].iloc[0]
            x = (window["date"] - first_date).dt.days.values.astype(float)
            y = window["admissions"].values.astype(float)

            # Check condition number of Vandermonde matrix
            V = np.vander(x, N=3, increasing=True)
            cond = np.linalg.cond(V)

            if cond > 1e6:
                # Ill-conditioned: fall back to linear fit
                slope, intercept = np.polyfit(x, y, 1)
                target_x = float((target_end_date - first_date).days)
                trend_extrap = slope * target_x + intercept
                if trend_extrap < 0:
                    trend_extrap = 0.0
                window_mean = float(y.mean())
                if slope < 0 and trend_extrap < window_mean:
                    trend_extrap = window_mean
                trend_forecast = trend_extrap
            else:
                # Fit quadratic
                coeffs = np.polyfit(x, y, 2)
                a2 = coeffs[0]  # leading coefficient

                target_x = float((target_end_date - first_date).days)
                quad_extrap = a2 * target_x**2 + coeffs[1] * target_x + coeffs[2]

                window_mean = float(y.mean())

                if a2 > 0:
                    # Accelerating: use quadratic value directly
                    if quad_extrap < 0:
                        quad_extrap = 0.0
                    trend_forecast = quad_extrap
                else:
                    # Decelerating: guard against unreasonably low values
                    if quad_extrap < 0 or quad_extrap < window_mean:
                        trend_forecast = window_mean
                    else:
                        trend_forecast = quad_extrap

                # Final safety: ensure finite
                if not math.isfinite(trend_forecast):
                    trend_forecast = window_mean

        # Blend with annual analogue
        forecast = 0.75 * trend_forecast + 0.25 * annual
    else:
        # Long-lag branch: parent's interpolated persistence-analogue blend
        if lag_days <= 178:
            w_p = 1.0 - (lag_days - 28) / 150.0 * 0.8
        else:
            w_p = 0.2

        # Ensure weight is in [0, 1]
        w_p = max(0.0, min(1.0, w_p))

        forecast = w_p * persistence + (1.0 - w_p) * annual

    # Ensure nonnegative and finite
    forecast = max(0.0, forecast)
    if not math.isfinite(forecast):
        forecast = persistence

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
