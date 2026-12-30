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

You are an expert time-series data scientist and Python programmer. Create a single-file program for one-week-ahead point forecasting of weekly Illinois influenza hospital admissions.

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
- 2022-10-01,10
- 2022-10-08,12
- 2022-10-15,28
- 2024-04-13,186
- 2024-04-20,122
- 2024-04-27,86

Across validation inputs, history length ranges from 83 to 138 rows. The largest calendar gap is 7 days, and the last released observation can lag target_end_date by up to 203 days. These are input-availability facts, not target values.

Validation origins by lag from the latest released observation to target_end_date: 14 days (28 origins), 161 days (1 origins), 168 days (1 origins), 175 days (1 origins), 182 days (1 origins), 189 days (1 origins), 196 days (1 origins), 203 days (1 origins).

# Fixed forecast inputs
```json
{"short_lag": {"issue_date": "2024-11-13", "target_end_date": "2024-11-23", "target_lag_days": 14, "history_rows": 111, "recent_rows": [{"date": "2024-10-05", "admissions": 2}, {"date": "2024-10-12", "admissions": 1}, {"date": "2024-10-19", "admissions": 5}, {"date": "2024-10-26", "admissions": 12}, {"date": "2024-11-02", "admissions": 27}, {"date": "2024-11-09", "admissions": 34}], "calendar_rows": [{"date": "2023-11-25", "admissions": 102}, {"date": "2023-11-11", "admissions": 54}]}, "long_lag": {"issue_date": "2024-11-06", "target_end_date": "2024-11-16", "target_lag_days": 203, "history_rows": 83, "recent_rows": [{"date": "2024-03-23", "admissions": 216}, {"date": "2024-03-30", "admissions": 204}, {"date": "2024-04-06", "admissions": 182}, {"date": "2024-04-13", "admissions": 186}, {"date": "2024-04-20", "admissions": 122}, {"date": "2024-04-27", "admissions": 86}], "calendar_rows": [{"date": "2023-11-18", "admissions": 72}, {"date": "2023-04-29", "admissions": 19}]}}
```

# Ancestor path ending at the selected parent

```json
[{"node_id": "n000", "status": "PASS", "mae": 275.22857142857146, "summary": "Stage 1 persistence baseline"}, {"node_id": "n001", "status": "PASS", "mae": 450.6, "summary": "Seasonal recurrence: admissions at a given calendar week repeat approximately year-over-year. Primary signal is the value at the same calendar position last year. Most reliable in long_lag where no  | Annual Analogue forecast for weekly Illinois influenza hospital admissions.\n\nMechanism: The forecast is the observed admissions value from the same calendar\nposition last year (target_end_date - 364"}, {"node_id": "n005", "status": "PASS", "mae": 278.88789115646256, "summary": "Fitting a linear trend to the last 4–6 weeks and extrapolating to target_end_date captures the momentum of flu season onset or decline better than flat persistence. During ramp-up (e.g., values risi | Linear trend extrapolation for short-lag, annual analogue for long-lag.\n\nMechanism:\n- Compute lag_days = (target_end_date - last_observation_date).days\n- If lag_days <= 28: Take the last 6 observati"}, {"node_id": "n013", "status": "PASS", "mae": 226.25355102040817, "summary": "The seasonal analogue (admissions at the same calendar position last year) encodes the expected seasonal level that the parent discards entirely in short-lag mode. When the flu season is ramping up, | Seasonal-Anchored Trend for one-week-ahead forecasting of weekly Illinois\ninfluenza hospital admissions.\n\nMechanism:\n- Compute lag_days = (target_end_date - last_observation_date).days\n- If lag_days"}, {"node_id": "n029", "status": "PASS", "mae": 305.93167315381913, "summary": "During flu onset, weekly admissions grow approximately exponentially rather than linearly. Fitting a log-linear model to the last 4-6 weeks (when values exceed a minimum threshold) captures the acce | Exponential Growth Trend for Short-Lag: one-week-ahead forecasting of weekly\nIllinois influenza hospital admissions.\n\nMechanism:\n- Compute lag_days = (target_end_date - last_observation_date).days\n-"}]
```

# Selected parent result

```json
{"mae": 305.93167315381913, "status": "PASS", "successful_weeks": 35, "total_weeks": 35, "error_category": null, "error_messages": []}
```

# Selected parent source

```python
#!/usr/bin/env python3
"""
Exponential Growth Trend for Short-Lag: one-week-ahead forecasting of weekly
Illinois influenza hospital admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observation_date).days
- If lag_days > 28: use long-lag annual analogue logic (unchanged from parent).
- If lag_days <= 28 and len(df) >= 4:
  a. Take the last min(6, len(df)) observations.
  b. If at least 4 of these values are >= 5 and all are > 0:
     Fit log-linear model y = exp(a + b*x) via numpy polyfit on (x, log(y)).
     If b > 0 (accelerating):
       - Compute trend_exp = exp(a + b * x_target)
       - Find seasonal analogue: observation closest to (target_end_date - 364 days) within ±14 days.
       - If seasonal found: forecast = 0.6 * trend_exp + 0.4 * seasonal
       - Else: forecast = trend_exp
     If b <= 0 or result non-finite: fall back to parent's linear trend + seasonal blend.
  c. If fewer than 4 values >= 5 or any value is 0 or polyfit fails:
     fall back to parent's linear trend + seasonal blend.
- If lag_days <= 28 and len(df) in [2, 3]: use parent's linear trend + seasonal blend.
- If lag_days <= 28 and len(df) == 1: use the single value.
- Fallback for empty df: forecast = 0.0.
- All forecasts clamped to max(0, value).

Deviation from plan: The plan specifies fitting on all n values in the window.
If any value is 0, log(0) is undefined, so we fall back to the linear trend.
This is a necessary guard against undefined behavior. Additionally, we check
that the exponential result is finite before using it.
"""

import json
import os
import numpy as np
import pandas as pd


def _linear_trend_blend(df, target_end_date):
    """Parent's linear trend + seasonal blend for short-lag cases."""
    n = min(6, len(df))
    window = df.iloc[-n:].reset_index(drop=True)
    y = window["admissions"].values.astype(float)
    first_date = window.iloc[0]["date"]
    x = np.arange(n, dtype=float)

    try:
        coeffs = np.polyfit(x, y, 1)
        slope, intercept = coeffs
        x_target = (target_end_date - first_date).days / 7.0
        trend = slope * x_target + intercept
        trend = max(0.0, float(trend))
    except Exception:
        trend = max(0.0, float(df.iloc[-1]["admissions"]))

    # Find seasonal analogue
    anchor = target_end_date - pd.Timedelta(days=364)
    date_diffs = (df["date"] - anchor).abs()
    mask = date_diffs <= pd.Timedelta(days=14)

    if mask.any():
        candidates = df[mask]
        closest_idx = (candidates["date"] - anchor).abs().idxmin()
        seasonal = float(df.loc[closest_idx, "admissions"])
        forecast = 0.6 * trend + 0.4 * seasonal
    else:
        forecast = trend

    return max(0.0, float(forecast))


def _long_lag_forecast(df, target_end_date):
    """Long-lag: annual analogue logic (parent's approach)."""
    anchor = target_end_date - pd.Timedelta(days=364)
    date_diffs = (df["date"] - anchor).abs()

    # Try ±7 days first
    mask_7 = date_diffs <= pd.Timedelta(days=7)
    if mask_7.any():
        candidates = df[mask_7]
        closest_idx = (candidates["date"] - anchor).abs().idxmin()
        return float(df.loc[closest_idx, "admissions"])
    else:
        # Try ±14 days
        mask_14 = date_diffs <= pd.Timedelta(days=14)
        if mask_14.any():
            candidates = df[mask_14]
            closest_idx = (candidates["date"] - anchor).abs().idxmin()
            return float(df.loc[closest_idx, "admissions"])
        else:
            # Fallback: median of observations in the same month of the prior year
            target_month = target_end_date.month
            prior_year = target_end_date.year - 1

            month_mask = (df["date"].dt.month == target_month) & (
                df["date"].dt.year == prior_year
            )
            if month_mask.any():
                return float(df.loc[month_mask, "admissions"].median())
            else:
                # Last resort: overall median
                return float(df["admissions"].median()) if len(df) > 0 else 0.0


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

        if lag_days <= 28 and len(df) >= 4:
            # Try exponential growth trend
            n = min(6, len(df))
            window = df.iloc[-n:].reset_index(drop=True)
            y = window["admissions"].values.astype(float)
            first_date = window.iloc[0]["date"]
            x = np.arange(n, dtype=float)

            used_exp = False
            if np.sum(y >= 5) >= 4 and np.all(y > 0):
                try:
                    log_y = np.log(y)
                    coeffs = np.polyfit(x, log_y, 1)
                    b, a = coeffs  # polyfit returns [slope, intercept]
                    if b > 0:
                        x_target = (target_end_date - first_date).days / 7.0
                        trend_exp = float(np.exp(a + b * x_target))
                        if np.isfinite(trend_exp) and trend_exp >= 0:
                            # Find seasonal analogue
                            anchor = target_end_date - pd.Timedelta(days=364)
                            date_diffs = (df["date"] - anchor).abs()
                            mask = date_diffs <= pd.Timedelta(days=14)

                            if mask.any():
                                candidates = df[mask]
                                closest_idx = (
                                    (candidates["date"] - anchor).abs().idxmin()
                                )
                                seasonal = float(df.loc[closest_idx, "admissions"])
                                forecast = 0.6 * trend_exp + 0.4 * seasonal
                            else:
                                forecast = trend_exp

                            forecast = max(0.0, float(forecast))
                            used_exp = True
                except Exception:
                    pass

            if not used_exp:
                # Fall back to parent's linear trend + seasonal blend
                forecast = _linear_trend_blend(df, target_end_date)

        elif lag_days <= 28 and len(df) >= 2:
            # Short-lag with 2-3 observations: use parent's linear trend + seasonal blend
            forecast = _linear_trend_blend(df, target_end_date)

        elif lag_days <= 28 and len(df) == 1:
            # Only one observation
            forecast = max(0.0, float(df.iloc[-1]["admissions"]))

        else:
            # Long-lag: annual analogue logic
            forecast = _long_lag_forecast(df, target_end_date)
            forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```
