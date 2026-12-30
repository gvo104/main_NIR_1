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

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Florida influenza hospital admissions.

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
- 2022-10-01,78
- 2022-10-08,113
- 2022-10-15,101
- 2024-04-13,328
- 2024-04-20,243
- 2024-04-27,266

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 53}, {"date": "2024-10-12", "admissions": 17}, {"date": "2024-10-19", "admissions": 135}, {"date": "2024-10-26", "admissions": 113}, {"date": "2024-11-02", "admissions": 101}, {"date": "2024-11-09", "admissions": 347}], "calendar_rows": [{"date": "2023-11-25", "admissions": 701}, {"date": "2023-11-11", "admissions": 462}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 428}, {"date": "2024-03-30", "admissions": 404}, {"date": "2024-04-06", "admissions": 314}, {"date": "2024-04-13", "admissions": 328}, {"date": "2024-04-20", "admissions": 243}, {"date": "2024-04-27", "admissions": 266}], "calendar_rows": [{"date": "2023-11-18", "admissions": 652}, {"date": "2023-04-29", "admissions": 137}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 407.74285714285713, "summary": "Stage 1 persistence baseline"}, {"node_id": "n003", "status": "PASS", "mae": 437.5027941426551, "summary": "Primary signal: ratio of current season's recent level to last year's same period, applied to last year's target value. Expected effect: adjusts the annual analogue for year-to-year intensity differ | Seasonal Ratio (scaled annual analogue) for weekly Florida influenza hospital admissions.\n\nMechanism:\n  1. Compute ratio = last_obs.admissions / last_year_same_period.admissions\n     (last_year_same"}, {"node_id": "n008", "status": "PASS", "mae": 373.8114285714286, "summary": "For short-lag origins (14-day gap), the last observation is highly predictive and the seasonal ratio adds noise (parent worse than baseline). For long-lag origins (161-203 day gap), the last observa | Lag-aware blend of persistence and seasonal analogue for weekly Florida influenza hospital admissions.\n\nMechanism:\n  1. Read history.csv and task.json.\n  2. Compute last_obs (last row) and target_en"}, {"node_id": "n019", "status": "PASS", "mae": 345.5348299319728, "summary": "For short-lag origins, the recent trend (direction and speed of change) contains predictive information that level-only persistence discards. When admissions are accelerating, a linear trend extrapo | Trend-extrapolated persistence component for weekly Florida influenza hospital admissions.\n\nMechanism:\n  1. Read history.csv and task.json.\n  2. Compute lag_days = (target_end_date - last_obs_date)."}, {"node_id": "n040", "status": "PASS", "mae": 355.23586258503406, "summary": "For 14-day origins, recent slope is informative but the parent's undamped OLS extrapolation can overshoot a transient weekly spike. Damping the slope increment while retaining the 52-week seasonal a | Damped short-horizon trend with seasonal anchor for weekly Florida influenza hospital admissions.\n\nMechanism:\n  1. Read history.csv and task.json; sort by date and align all calculations to target_e"}]
```

# Selected parent result

```json
{"mae": 355.23586258503406, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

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
