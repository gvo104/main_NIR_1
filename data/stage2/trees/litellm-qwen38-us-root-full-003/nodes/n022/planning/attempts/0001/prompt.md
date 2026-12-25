# Planning contract

Select K independently implementable directions for the supplied parent. Base the selection on the released data, the parent's code and aggregate score, and the ancestor path. A score difference is evidence about overall performance, not about why or on which dates a method failed.

For a successful parent, compare plausible predictive signals and assumptions before selecting the directions. Ask what information the parent discards and which methods could use it at the measured lead times. Prefer alternatives whose core forecast mechanisms differ when supported by the inputs. A change to a window, weight, or switch between the same estimates is a refinement. Retain refinements with a concrete expected benefit. For a failed parent, propose repairs to the failing operation that preserve its interface and intended method.

Use only rows released by the issue date. Resolve dates and horizons on the calendar. For a learned method, state how historical training features match the information and horizon available at forecast time. Provide a fallback for missing prerequisites, including zero denominators whenever relevant.

Each direction must use one supplied fixed input as its check. Use its case ID and list one to three distinct observation dates shown in its recent or calendar rows. These dates must be available to the forecast on that input. State the expected branch or a verifiable result on that case. Use the actual dates and values in the supplied cases. Prefer a branch or invariant when exact forecast arithmetic is cumbersome. Do not invent a separate dated example.

Return only one JSON object with the top-level key "directions" containing exactly K elements. Each element must have exactly the following fields:

```json
{
  "title": "<short name>",
  "hypothesis": "<signal, expected effect and when>",
  "rationale": "<one observation from the supplied context>",
  "implementation_instructions": "<steps, required inputs and fallback>",
  "check": {
    "case_id": "<short_lag or long_lag>",
    "observation_dates": ["<YYYY-MM-DD from that case>"],
    "expected": "<one short statement of branch or expected result>"
  }
}
```

Keep the directions concise. Each text field has a 3000-character limit, except titles (120) and the check expectation (400). Output the final object directly, without a Markdown fence.

K = 2

# Task

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly US influenza hospital admissions.

The program is evaluated independently at 35 rolling forecast origins. At each origin it receives only:
- ./input/history.csv with columns date,admissions;
- ./input/task.json with issue_date, reference_date, and target_end_date.

It must write exactly one finite nonnegative numeric forecast to ./working/prediction.json as {"prediction": number}. The score is mean absolute error (MAE) over all origins; lower is better. A candidate receives no MAE unless all 35 origins succeed.

history.csv contains only observations published by issue_date. Dates are authoritative and the history can contain large seasonal gaps. The last row is not necessarily the week before target_end_date, and row offsets such as n-52 are not calendar-year lags unless dates prove that they are. Align every forecast to target_end_date from task.json and never use future observations.

The sandbox has no network or secrets. Available packages are the Python standard library, NumPy, pandas, scikit-learn, SciPy, statsmodels, XGBoost, and LightGBM. Keep execution deterministic and comfortably below 120 seconds for one origin.

# Released inputs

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

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 287}, {"date": "2024-10-12", "admissions": 261}, {"date": "2024-10-19", "admissions": 548}, {"date": "2024-10-26", "admissions": 1070}, {"date": "2024-11-02", "admissions": 1440}, {"date": "2024-11-09", "admissions": 2516}], "calendar_rows": [{"date": "2023-11-25", "admissions": 4387}, {"date": "2023-11-11", "admissions": 2776}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 5911}, {"date": "2024-03-30", "admissions": 5445}, {"date": "2024-04-06", "admissions": 4951}, {"date": "2024-04-13", "admissions": 3957}, {"date": "2024-04-20", "admissions": 2860}, {"date": "2024-04-27", "admissions": 2337}], "calendar_rows": [{"date": "2023-11-18", "admissions": 3422}, {"date": "2023-04-29", "admissions": 909}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 6332.714285714285, "summary": "Stage 1 persistence baseline"}, {"node_id": "n001", "status": "PASS", "mae": 9213.828571428572, "summary": "The influenza season repeats annually with similar timing and magnitude. The value at the same calendar week in the prior year is a strong predictor, especially when the target is in the rising or p | Annual Analogue forecaster for weekly US influenza hospital admissions.\n\nMechanism: The influenza season repeats annually with similar timing and magnitude.\nThe value at the same calendar week in th"}, {"node_id": "n004", "status": "PASS", "mae": 6257.119771428572, "summary": "For short-lag origins (14 days), the current level (last observed value) is a stronger 1-week-ahead predictor than last year's same-week value; for long-lag origins (>100 days), the seasonal pattern | Lag-adaptive persistence-analogue blend for weekly US influenza hospital admissions.\n\nMechanism:\n  - For short-lag origins (lag_days <= 28), the last observed value (persistence)\n    is the stronges"}, {"node_id": "n010", "status": "PASS", "mae": 6139.392628571429, "summary": "During the influenza season, weekly admissions exhibit strong directional momentum. A linear trend fitted to the last 3-4 observations and extrapolated to target_end_date captures this momentum, red | Trend-extrapolated short-lag forecast for weekly US influenza hospital admissions.\n\nMechanism:\n  - For short-lag origins (lag_days <= 28), fit a linear trend to the last\n    min(4, len(df)) observat"}, {"node_id": "n022", "status": "PASS", "mae": 6543.796914285724, "summary": "During the influenza season's rising phase, weekly admissions exhibit positive curvature (accelerating growth). A quadratic fit to the last 5 observations captures this curvature and produces a high | Quadratic trend extrapolation for short-lag origins in weekly US influenza hospital admissions forecasting.\n\nMechanism:\n  - For short-lag origins (lag_days <= 28), fit a quadratic (degree 2) polynom"}]
```

# Selected parent result

```json
{"mae": 6543.796914285724, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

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
